r"""Grid and mesh helpers."""

import math
from appa2 import riops
from abc import ABC, abstractmethod
import torch
from xarray import DataArray

from scipy.spatial import KDTree
from torch import LongTensor, Tensor
from typing import Final, Optional, Sequence, Literal, get_args



# Geometry describes coordinate layout. Polar filtering is independent of layout.
RECTILINEAR_GRIDS = Literal["glorys", "glorys_25", "era5"]
CURVILINEAR_GRIDS = Literal["riops"]
SUPPORTED_GRIDS = Literal[RECTILINEAR_GRIDS, CURVILINEAR_GRIDS]
POLAR_GRIDS = Literal["riops", "glorys_25", "era5"]
GLORYS_MIN_LAT: Final[float] = 24.5
GLORYS_25_MIN_LAT: Final[float] = 25
ERA5_MIN_LAT: Final[float] = 25

def latlon_to_xyz(grid: Tensor) -> Tensor:
    r"""Converts a latitude-longitude grid to 3D cartes`ian coordinates.

    Reference:
        | GraphCast: Learning skillful medium-range global weather forecasting
        | https://github.com/google-deepmind/graphcast

    Arguments:
        grid: The latitude-longitude grid to convert, with shape :math:`(*, 2)`.

    Returns:
        The cartesian grid, with shape :math:`(*, 3)`.
    """

    lat, lon = torch.deg2rad(grid).unbind(dim=-1)
    lat = torch.pi / 2 - lat

    x = torch.sin(lat) * torch.cos(lon)
    y = torch.sin(lat) * torch.sin(lon)
    z = torch.cos(lat)

    return torch.stack((x, y, z), dim=-1)


def xyz_to_latlon(grid: Tensor) -> Tensor:
    r"""Converts a 3D cartesian grid to latitude-longitude coordinates.

    Arguments:
        grid: The 3D cartesian grid to convert, with shape :math:`(*, 3)`.

    Returns:
        The latitude-longitude grid, with shape :math:`(*, 2)`.
    """

    x, y, z = grid.unbind(dim=-1)

    lat = torch.asin(z) * 180 / torch.pi
    lon = torch.atan2(y, x) * 180 / torch.pi

    return torch.stack((lat, lon), dim=-1)


def arc_to_chord(arc: float) -> float:
    r"""Converts arc length to chord length.

    Wikipedia:
        https://wikipedia.org/wiki/Chord_(geometry)

    Arguments:
        arc: The arc length, expressed in [rad].

    Returns:
        The chord length, dimensionless.
    """

    return 2 * math.sin(arc / 2)


def chord_to_arc(chord: float) -> float:
    r"""Converts chord length to arc length.

    Wikipedia:
        https://wikipedia.org/wiki/Chord_(geometry)

    Arguments:
        chord: The chord length, dimensionless.

    Returns:
        The arc length, expressed in [rad].
    """

    return 2 * math.asin(chord / 2)




class PolarCapFilter:
    """Latitude thresholds for consecutive, cyclic longitude bands.

    min_latitudes[i] applies to the band from longitude_bands[i - 1]
    eastward to longitude_bands[i]. The first band wraps across
    the dateline.

    For example, with longitude_bands=[-100, 100] and min_latitudes=[43, 25],
    43°N applies from 100°E eastward across the dateline to 100°W.
    25°N applies from 100°W eastward through 0° to 100°E.

    Longitude bands include their western boundary and exclude
    their eastern boundary. Latitude thresholds are inclusive.
    """

    def __init__(
        self,
        longitude_bands: Sequence[float],
        min_latitudes: Sequence[float],
    ):
        longitudes = tuple(float(x) for x in longitude_bands)
        latitudes = tuple(float(x) for x in min_latitudes)

        if not longitudes or len(longitudes) != len(latitudes):
            raise ValueError(
                "longitudes and latitudes must have the same nonzero length."
            )

        if not all(math.isfinite(x) for x in (*longitudes, *latitudes)):
            raise ValueError("All coordinates must be finite.")

        if not all(-180 <= x < 180 for x in longitudes):
            raise ValueError("Longitudes must be in [-180, 180).")

        if any(a >= b for a, b in zip(longitudes, longitudes[1:])):
            raise ValueError("Longitudes must be strictly increasing.")

        if not all(-90 <= x <= 90 for x in latitudes):
            raise ValueError("Latitudes must be in [-90, 90].")

        self.longitudes = longitudes
        self.latitudes = latitudes

    def __call__(self, vertices: torch.Tensor) -> torch.Tensor:
        """Return a Boolean keep mask for vertices shaped (N, 2)."""
        if vertices.ndim != 2 or vertices.shape[1] != 2:
            raise ValueError("vertices must have shape (N, 2): latitude, longitude.")

        lat = vertices[:, 0]
        lon = (vertices[:, 1] + 180) % 360 - 180

        boundaries = vertices.new_tensor(self.longitudes)
        thresholds = vertices.new_tensor(self.latitudes)

        # Find the band ending at the next longitude boundary.
        # Values beyond the last boundary wrap to the first band.
        band = torch.bucketize(lon.contiguous(), boundaries, right=True)
        band = band % len(self.longitudes)

        return lat >= thresholds[band]



def ORG_vertices_per_lat(latitude_idx: int) -> int:
    r"""Returns the number of longitude vertices per latitude index. The first index has to be 1.

    Arguments:
        latitude_idx: The latitude index :math:`i`.

    Returns:
        The number of longitude points :math:`M_i`.
    """

    assert latitude_idx > 0
    return latitude_idx * 4 + 16


def create_ORG(N: int) -> Tensor:
    r"""Creates an approximate octahedral reduced Gaussian (ORG) grid.

    References:
        | Introducing the octahedral reduced Gaussian grid
        | https://confluence.ecmwf.int/display/FCST/Introducing+the+octahedral+reduced+Gaussian+grid

    Arguments:
        N: The number of latitude lines per hemisphere of the grid.

    Returns:
        The ORG vertices, with shape :math:`(2 \sum_{i = 1}^N M_i, 2)`. A point is a latitude-longitude pair.
    """

    vertices = []
    latitude_lines = torch.linspace(90 / (2 * N), 90 - 90 / (2 * N), N)
    for i, lat in enumerate(latitude_lines):
        M_i = ORG_vertices_per_lat(i + 1)

        lon = torch.linspace(0, 360 - 360 / M_i, M_i)
        lon[lon > 180] = lon[lon > 180] - 360

        abs_lat = torch.abs(lat - 90)
        abs_lat = abs_lat.expand(M_i)

        vertices.append(torch.stack((abs_lat, lon), axis=-1))
        vertices.append(torch.stack((-abs_lat, lon), axis=-1))

    return torch.concatenate(vertices)


class BaseGrid(ABC):
    """Native grid geometry in degrees."""

    @property
    @abstractmethod
    def resolution(self) -> float:
        """Nominal latitude spacing in degrees."""

    @abstractmethod
    def get_coords(self) -> Tensor:
        """Return (latitude, longitude) pairs in native node order."""


class RiopsGrid(BaseGrid):
    """CREG12 conventions for paired tracer coordinates and cell metrics."""

    horizontal_dims = ("y", "x")
    navigation_names = ("nav_lat", "nav_lon")
    navigation = staticmethod(riops.navigation)
    geometry = staticmethod(riops.geometry)
    areas = staticmethod(riops.areas)

    # Nominal spacing only, never used for area weighting.
    @property
    def resolution(self) -> float:
        return 1 / 12

    def get_coords(self):
        return torch.from_numpy(self.geometry().reshape(-1, 2))


class N320Grid(BaseGrid):
    """Legacy 0.25° grid with descending latitude and longitude starting at zero."""

    @property
    def resolution(self) -> float:
        return 0.25

    def get_coords(self) -> Tensor:
        lat = torch.linspace(90, -90, 721)
        lon = torch.linspace(0, 360 - 360 / 1440, 1440)
        lon[720:] = lon[720:] - 360
        return torch.cartesian_prod(lat, lon)


class ERA5Grid(BaseGrid):
    """Regular ERA5 grid in ascending latitude and longitude order."""

    def __init__(self, min_lat: float = -90.0):
        if not -90 <= min_lat <= 90:
            raise ValueError("min_lat must be between -90 and 90 degrees.")
        self.min_lat = min_lat

    @property
    def resolution(self) -> float:
        return 0.25

    def get_coords(self) -> Tensor:
        lat = torch.linspace(-90, 90, 721)
        lon = torch.linspace(-180, 179.75, 1440)
        return torch.cartesian_prod(lat[lat >= self.min_lat], lon)


class GlorysGrid(BaseGrid):
    """GLORYS grid with a common stride along both axes."""

    def __init__(self, min_lat: float = GLORYS_MIN_LAT, subsample: int = 1):
        if not -80 <= min_lat <= 90:
            raise ValueError("min_lat must be between -80 and 90 degrees.")
        if isinstance(subsample, bool) or not isinstance(subsample, int) or subsample < 1:
            raise ValueError("subsample must be a positive integer.")
        self.min_lat = min_lat
        self.subsample = subsample

    @property
    def resolution(self) -> float:
        return self.subsample / 12

    def get_coords(self) -> Tensor:
        lat = -80 + torch.arange(0, 2041, self.subsample, dtype=torch.float64) / 12
        lon = -180 + torch.arange(0, 4320, self.subsample, dtype=torch.float64) / 12
        return torch.cartesian_prod(lat[lat >= self.min_lat], lon).float()


def _wet_mask_grid(grid_name: SUPPORTED_GRIDS, wet_mask: DataArray) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Sort rectilinear axes and preserve native order for paired coordinates."""
    if grid_name not in get_args(SUPPORTED_GRIDS):
        raise ValueError(f"Unsupported wet-mask grid {grid_name!r}.")
    if grid_name in get_args(CURVILINEAR_GRIDS):
        native = OriginalGrid(grid_name).grid
        field = wet_mask.transpose(*native.horizontal_dims)
        coords = torch.from_numpy(native.navigation(field).reshape(-1, 2))
        return coords, coords[:, 0], coords[:, 1], torch.tensor(field.values == 1)
    if grid_name in get_args(RECTILINEAR_GRIDS):
        field = wet_mask.transpose("latitude", "longitude")
        lat = torch.tensor(field.latitude.values, dtype=torch.float64)
        lon = torch.tensor(field.longitude.values, dtype=torch.float64)
        lat, lat_order = lat.sort()
        lon, lon_order = ((lon + 180) % 360 - 180).sort()
        for axis in (lat, lon):
            if not axis.numel() or not axis.isfinite().all() or (axis.diff() <= 0).any():
                raise ValueError("Wet-mask coordinates must be finite, nonempty and unique.")
        wet = torch.tensor(field.values == 1)[lat_order][:, lon_order]
        coords = torch.cartesian_prod(lat, lon)
    else:
        raise NotImplementedError(f"Wet-mask coordinates for {grid_name!r} are not implemented.")

    return coords, lat, lon, wet


class WetMaskSampler:
    """Sample a wet mask on a regular or curvilinear grid using spherical distances.

    Both methods reject vertices farther than one nominal native grid spacing
    from the nearest full-grid centre, including dry centres. This limits
    extrapolation to a small buffer beyond the outermost centres. Coverage
    is independent of the mesh level and pooling radius.

    For covered vertices, "nearest" returns the combined mask flag of that
    same nearest centre. "ocean_distance" instead checks whether any retained
    wet centre lies within max_arc radians. A covered inland vertex can
    therefore be retained even when its nearest centre is dry.

    Both methods reuse a KDTree of full-grid unit vectors. "ocean_distance"
    also builds a second tree over the filtered ocean centres.
    """

    def __init__(
        self, grid_name: SUPPORTED_GRIDS, *, full_grid: Tensor, ocean_coords: Tensor,
        mask: Tensor, method: str = "nearest",
    ):
        """Sample the combined mask on full_grid or measure distance to full_grid[mask].

        ocean_coords is the already filtered grid returned by OriginalGrid.get_coords.
        Both coordinate tensors contain latitude and longitude in degrees.
        """
        if method not in ("nearest", "ocean_distance"):
            raise NotImplementedError(f"Wet-mask selection method {method!r} is not implemented.")
        if mask.dtype != torch.bool or mask.shape != (len(full_grid),):
            raise ValueError("Expected one Boolean mask value per native grid point.")

        self.method = method
        self._wet = mask.cpu()
        spacing = math.radians(OriginalGrid(grid_name).resolution)
        # Include points exactly one spacing away despite spherical conversion roundoff.
        self._coverage_chord = arc_to_chord(spacing) + 8 * torch.finfo(torch.float64).eps
        self._full_tree = KDTree(latlon_to_xyz(full_grid.detach().cpu().double()))
        self._ocean_tree = (
            KDTree(latlon_to_xyz(ocean_coords.detach().cpu().double()))
            if method == "ocean_distance" else None
        )

    def __call__(self, vertices: Tensor, *, max_arc: Optional[float] = None) -> Tensor:
        """Check native coverage first, then apply the wet-cell selection rule."""
        if self.method == "ocean_distance" and (max_arc is None or not 0 < max_arc <= math.pi):
            raise ValueError("ocean_distance requires max_arc in (0, pi] radians.")

        xyz = latlon_to_xyz(vertices.detach().to(device="cpu", dtype=torch.float64))
        distances, indices = self._full_tree.query(xyz)
        covered = torch.as_tensor(distances) <= self._coverage_chord
        keep = torch.zeros_like(covered)
        if covered.any():
            if self._ocean_tree is None:
                keep[covered] = self._wet[torch.as_tensor(indices)[covered]]
            else:
                wet_distances, _ = self._ocean_tree.query(xyz[covered])
                keep[covered] = torch.as_tensor(wet_distances) <= arc_to_chord(max_arc)
        return keep.to(vertices.device)


class OriginalGrid:
    """Select a native grid and apply optional filters in native node order."""

    def __init__(self, grid_name: SUPPORTED_GRIDS):
        self.grid_name = grid_name
        self.grid: BaseGrid
        if grid_name in ("n_320"):
            self.grid = N320Grid()
        elif grid_name == "glorys":
            self.grid = GlorysGrid()
        elif grid_name == "glorys_25":
            self.grid = GlorysGrid(GLORYS_25_MIN_LAT, subsample=3)
        elif grid_name == "era5":
            self.grid = ERA5Grid(ERA5_MIN_LAT)
        elif grid_name == "riops":
            self.grid = RiopsGrid()
        else:
            raise ValueError(f"Unsupported grid {grid_name!r}.")

    @property
    def resolution(self) -> float:
        return self.grid.resolution

    def get_coords(
        self,
        polar_cap_filter: Optional[PolarCapFilter] = None,
        wet_mask: Optional[DataArray] = None,
        *, return_full_grid: bool = False,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        """Return retained coordinates, the native-order mask and optionally the full grid."""

        coord = self.grid.get_coords()
        mask = (
            polar_cap_filter(coord) if polar_cap_filter is not None
            else torch.ones(len(coord), dtype=torch.bool)
        )
        if wet_mask is not None:
            mask_coords, _, _, wet = _wet_mask_grid(self.grid_name, wet_mask)
            mask_coords = mask_coords.to(coord)
            if mask_coords.shape != coord.shape or not torch.allclose(
                mask_coords, coord, atol=1e-4, rtol=0,
            ):
                raise ValueError("Wet-mask coordinates do not match the full native grid.")
            mask = mask & wet.flatten()

        if return_full_grid:
            return coord[mask], mask, coord
        return coord[mask], mask

    def extend_inland(
        self, full_grid: Tensor, wet_mask: Tensor, sampler: WetMaskSampler,
        polar_cap_filter: Optional[PolarCapFilter] = None,
    ) -> tuple[Tensor, Tensor]:
        """Extend the retained native grid by one nominal spacing around wet centres.

        Pass the original polar-filtered wet mask and its ocean_distance sampler.
        Every candidate is a full-grid centre, so it passes the coverage check.
        Only dry candidates inside the optional polar cap and within one spacing
        of the original wet centres are added. Newly added cells do not seed
        further extension. Return coordinates and a new mask in native order.
        """
        if sampler.method != "ocean_distance":
            raise ValueError("Inland extension requires ocean_distance sampling.")
        candidates = ~wet_mask
        if polar_cap_filter is not None:
            candidates &= polar_cap_filter(full_grid)
        retained = wet_mask.clone()
        # Allow for float32 roundoff in the spherical coordinates at exactly one spacing.
        radius = math.radians(self.resolution) + 4 * torch.finfo(full_grid.dtype).eps
        retained[candidates] = sampler(full_grid[candidates], max_arc=radius)
        return full_grid[retained], retained


def _project(v):
    r"""Projects a vertex onto the unit sphere.

    Arguments:
        v: Vertex cartesian coordinates, with shape :math:`(*, 3)`.

    Returns:
        The projected vertex :math:`v / norm(v)`.
    """

    length = sum(x**2 for x in v) ** 0.5
    return [x / length for x in v]


def _mid_point(i, j, vertices, edges):
    r"""Creates or retrieves the midpoint of an edge and adds it to the vertex list.

    Arguments:
        i: The first vertex index.
        j: The second vertex index.
        vertices: The vertex list.
        edges: The edges dictionary.

    Returns:
        The midpoint index.
    """

    edge = tuple(sorted([i, j]))
    if edge not in edges:
        mid_point = _project([
            (vertices[i][0] + vertices[j][0]) / 2,
            (vertices[i][1] + vertices[j][1]) / 2,
            (vertices[i][2] + vertices[j][2]) / 2,
        ])
        edges[edge] = len(vertices)
        vertices.append(mid_point)
    return edges[edge]


def _edges_from_faces(faces: Sequence[Sequence[int]]):
    r"""Creates directed edges from triangular faces.

    Arguments:
        faces: The sequence of faces vertices.

    Returns:
        The dictionary of directed edges.
    """

    edges = {}
    for f in faces:
        for i, j in zip(range(3), range(-1, 2)):
            edges.setdefault(f[i], set()).add(f[j])
            edges.setdefault(f[j], set()).add(f[i])

    return edges


class Icosphere:
    """Construct and retain a full-sphere multi-mesh graph.

    Attributes:
        subdivisions: Number of face subdivisions.
        vertices: Full-sphere latitude-longitude coordinates in degrees,
            with shape (N, 2).
        edges: Full-sphere directed multi-mesh edges, including
            self-connections, with shape (E, 2).
    """

    def __init__(self, subdivisions: int = 6):
        if (
            isinstance(subdivisions, bool)
            or not isinstance(subdivisions, int)
            or subdivisions < 0
        ):
            raise ValueError("subdivisions must be a nonnegative integer.")

        self.subdivisions = subdivisions

        phi = (1 + 5**0.5) / 2
        vertices = [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ]
        vertices = [_project(v) for v in vertices]

        faces = [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ]

        multimesh = _edges_from_faces(faces)

        for _ in range(subdivisions):
            new_faces = []
            midpoint_cache = {}

            for v1, v2, v3 in faces:
                v12 = _mid_point(v1, v2, vertices, midpoint_cache)
                v23 = _mid_point(v2, v3, vertices, midpoint_cache)
                v31 = _mid_point(v3, v1, vertices, midpoint_cache)

                new_faces.extend([
                    [v1, v12, v31],
                    [v2, v23, v12],
                    [v3, v31, v23],
                    [v12, v23, v31],
                ])

            for k, neighbours in _edges_from_faces(new_faces).items():
                multimesh.setdefault(k, set()).update(neighbours)

            faces = new_faces

        for k in multimesh:
            multimesh[k].add(k)

        self.vertices = xyz_to_latlon(
            torch.tensor(vertices, dtype=torch.float32)
        )

        target = torch.cat([
            torch.full((len(neighbours),), k, dtype=torch.long)
            for k, neighbours in multimesh.items()
        ])
        source = torch.cat([
            torch.tensor(sorted(neighbours), dtype=torch.long)
            for neighbours in multimesh.values()
        ])
        self.edges = torch.stack([target, source], dim=-1)

    @property
    def num_vertices(self) -> int:
        """Number of vertices on the full sphere."""
        return self.vertices.shape[0]

    @property
    def resolution(self) -> float:
        """Nominal angular spacing in degrees from mean full-sphere area per vertex."""
        return math.degrees(math.sqrt(4 * math.pi / self.num_vertices))

    def get_wet_mask_radius(self, pooling_radius: float) -> float:
        """Return half the larger of the pooling radius and nominal spacing, in radians."""
        resolution = math.radians(self.resolution)
        # return max(pooling_radius / 2, resolution / 2)
        return pooling_radius

    def get_wet_mask(
        self,
        wet_mask_sampler: WetMaskSampler,
        vertices: Optional[Tensor] = None,
        *,
        max_arc: Optional[float] = None,
    ) -> Tensor:
        """Sample wet flags for the supplied vertices or the full sphere."""
        return wet_mask_sampler(self.vertices if vertices is None else vertices, max_arc=max_arc)

    def get_graph(
        self,
        polar_cap_filter: Optional[PolarCapFilter] = None,
        return_edges: bool = True,
        *,
        wet_mask_sampler: Optional[WetMaskSampler] = None,
        max_arc: Optional[float] = None,
    ):
        """Return the full or filtered graph.

        Returned tensors are independent copies of the stored graph.
        Filtering preserves vertex order and remaps edge indices.

        Returns:
            (vertices, edges) when return_edges=True.
            vertices otherwise.
        """
        if polar_cap_filter is None and wet_mask_sampler is None:
            if return_edges:
                return self.vertices.clone(), self.edges.clone()
            return self.vertices.clone()

        keep = (
            polar_cap_filter(self.vertices) if polar_cap_filter is not None
            else torch.ones(self.num_vertices, dtype=torch.bool, device=self.vertices.device)
        )

        if keep.dtype != torch.bool or keep.shape != (self.num_vertices,):
            raise ValueError(
                "polar_cap_filter must return a Boolean mask of shape (N,)."
            )

        if wet_mask_sampler is not None:
            wet = self.get_wet_mask(wet_mask_sampler, self.vertices[keep], max_arc=max_arc)
            polar_keep = keep
            keep = torch.zeros_like(polar_keep)
            keep[polar_keep] = wet

        vertices = self.vertices[keep]

        if not return_edges:
            return vertices

        # Remove edges touching discarded vertices.
        edges = self.edges[keep[self.edges].all(dim=1)]

        # Translate original indices into filtered vertex indices.
        old_to_new = torch.full_like(
            keep, -1, dtype=torch.long
        )
        old_to_new[keep] = torch.arange(
            vertices.shape[0],
            dtype=torch.long,
            device=keep.device,
        )
        edges = old_to_new[edges]

        return vertices, edges

    def get_hop_radius(self, n_hops: int) -> float:
        """Estimate an angular neighbourhood radius from full-sphere geometry.

        Uses the maximum distance to the k-th nearest vertex, where k
        approximates the number of vertices within n_hops mesh steps.

        Returns:
            Angular radius in radians.
        """

        if (
            isinstance(n_hops, bool)
            or not isinstance(n_hops, int)
            or n_hops < 0
        ):
            raise ValueError("n_hops must be a nonnegative integer.")

        if n_hops == 0:
            return 0.0

        query_xyz = latlon_to_xyz(self.vertices)
        num_vertices = query_xyz.shape[0]

        if num_vertices > 12:
            centres = query_xyz[12:]
            # Remove icosahedron edges (12 first) that only have 5 direct neighbors
            # The number of neighbors in an icosphere up to n hops is 1 + 3*n*(n+1)
            k=1 + 3 * n_hops * (n_hops + 1)
        else:
            # We are on ico-0
            centres = query_xyz
            k=1 + 2.5 * n_hops * (n_hops + 1)

        if k > num_vertices:
            raise ValueError(
                f"n_hops={n_hops} requires {k} nearest vertices, "
                f"but this sphere has only {num_vertices}."
            )

        query_kd = KDTree(query_xyz)
        hop_dist, _ = query_kd.query(centres, k=[k])
        # Take the maximum will ensure that every node is at least connected to its n_hop neighbors
        hop_dist = float(hop_dist.max())
        hop_arc = float(chord_to_arc(hop_dist))
        return hop_arc


def icosphere_nhops_edges(
    ico_query: Tensor,
    key: Tensor,
    n_hops: int,
) -> LongTensor:
    r"""Creates edge indices of n hops neighbors between any key points and icosphere query points.

    Arguments:
        ico_query: Query icosphere grid from which hops distance is inferred, with shape :math:`(M, 2)`.
        key: The key grid, with shape :math:`(N, 2)`.
        n_hops: Number of hops to delimit the neighborhood.

    Returns:
        The edge indices, with shape :math:`(E, 2)`.
    """

    query_xyz = latlon_to_xyz(ico_query)
    query_kd = KDTree(query_xyz)

    if query_xyz.shape[0] > 12:
        # Remove icosahedron edges (12 first) that only have 5 direct neighbors
        # The number of neighbors in an icosphere up to n hops is 1 + 3*n*(n+1)
        hop_dist, _ = query_kd.query(query_xyz[12:], k=1 + 3 * n_hops * (n_hops + 1))
    else:
        # We are on ico-0
        hop_dist, _ = query_kd.query(query_xyz, k=1 + 2.5 * n_hops * (n_hops + 1))

    # Take the maximum will ensure that every node is at least connected to its n_hop neighbors
    hop_dist = hop_dist.max()
    hop_arc = chord_to_arc(hop_dist)

    return create_edges(ico_query, key, max_arc=hop_arc)


def create_edges(
    query: Tensor,
    key: Tensor,
    max_arc: Optional[float] = None,
    neighbors: Optional[int] = None,
) -> LongTensor:
    r"""Creates edge indices of neighborhoods between key and query points.

    Arguments:
        query: The query grid, with shape :math:`(M, 2)`.
        key: The key grid, with shape :math:`(N, 2)`.
        max_arc: The maximum arc length between neighbors, expressed in [rad].
        neighbors: The number of nearest neighbors to extract for each query point. Overrides max_arc if greater than 0.

    Returns:
        The edge indices, with shape :math:`(E, 2)`.
    """

    M, _ = query.shape

    key_xyz = latlon_to_xyz(key)
    key_kd = KDTree(key_xyz)

    query_xyz = latlon_to_xyz(query)

    assert not (
        max_arc is None and neighbors is None
    ), "either 'max_arc' or 'neighbors' must be provided."

    if max_arc is None:
        _, key_indices = key_kd.query(query_xyz, k=neighbors, workers=-1)
        key_indices = torch.from_numpy(key_indices.flatten())
    else:
        key_indices = key_kd.query_ball_point(query_xyz, arc_to_chord(max_arc), workers=-1)
        neighbors = torch.as_tensor([len(ki) for ki in key_indices])
        key_indices = torch.cat([torch.as_tensor(ki) for ki in key_indices])

    query_indices = torch.arange(M).repeat_interleave(neighbors)

    return torch.stack((query_indices, key_indices), dim=-1).long()


def num_icosphere_vertices(icosphere_divisions: int) -> int:
    r"""Returns the number of vertices in an icosphere.

    Arguments:
        icosphere_divisions: The number of divisions of the icosphere.

    Returns:
        The number of vertices :math:`N`.
    """

    return 10 * 4**icosphere_divisions + 2
