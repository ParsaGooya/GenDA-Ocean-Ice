# RIOPS on the CREG12 tracer grid

Replace the `?` placeholders in `appa2/config/__init__.py` with the RIOPS paths.
In `appa2/data/const.py`, set inclusive training and validation date pairs
(YYYY-MM-DD) and exact deptht values in metres. Snapshots use the validation dates.

The contract below
is a proposed local layout, independent of the owners' weekly archive. The
reported native shape is 2198 × 1580 with 75 levels. Code reads actual sizes
and preserves y then x order, including across the date line.

| Input | Required contents |
| --- | --- |
| grid.nc | Copy nav_lat(y,x) and nav_lon(y,x) from a DIA T file. For area weighting add cell_area in m² or both e1t and e2t in metres. |
| daily/*.nc | One record per variable per day. Use time_counter, optional deptht, y and x. Include both navigation arrays in the first relevant file for each source. |
| context/*.nc | Static deptho, distance_to_shore and mask on the same grid with navigation. Match channel counts to the model configuration. |
| mask.nc | Owner tracer mask named mask(deptht,y,x), 1 wet and 0 dry, with physical depth coordinates and both navigation arrays. Remove singleton time first. |
| stats/state_forcing_stats.nc | Uses deptht for depth-dependent variables. Output of scripts/data/data_stats.py using state_grid=riops, consumed by the standardizer. Set PATH_RIOPS_FORCING to the daily forcing directory. |

For a small ocean-only check, use `get_dataset_specs("riops").dataset(...)` with
depth_variables=["thetao", "so"], surface_variables=[], context_variables=[]
and forcing_variables=[], choosing a covered interval and fill_nans=False.
Only grid.nc and daily tracer files are needed. Missing masks and bathymetry
are intentionally left external. Do not fill them with all-ocean or zero fields.

## Code paths and remaining decisions

- appa2/data/data_config.py and datasets.py select daily files and verify
  navigation on the first relevant file per source. Later horizontal checks compare only shape. The shared training scripts still request all names in
  appa2/data/const.py. Before training, reconcile DIA timestamps across weekly
  cycles, choose hourly reduction, and confirm the daily ice fields and units.
  Collocate staggered uo/vo and usi/vsi and verify their vector orientation
  before treating them as tracer fields. Duplicate days are rejected.
- appa2/grid.py and save.py build graph nodes and load the shallowest mask.
  Set PATH_RIOPS_WET_MASK to the prepared file. Enable graph pruning with
  grids.main=riops and grids.mask_land_on_main_grid=true. Use grids.extend_inland=true
  only with ocean_distance to add a one-spacing inland buffer to the native grid. Both methods require a native cell centre (wet or dry) within one
  nominal spacing (1/12° for RIOPS). Nearest sampling checks that centre's
  wet flag. Ocean-distance sampling separately checks for a wet centre within
  the mesh radius. Coverage allows a small buffer outside the grid.
- Autoencoder training uses a dynamic validity mask for the loss. Keep
  train.fill_nans=false so missing targets remain identifiable. The static
  graph mask controls node selection separately.
  Disable loss.latitude_weighting for unweighted experiments without metrics.
  Level weights from depth centres do not account for partial bottom cells.
  Verify restart fse3t_n units, timing and vertical coordinates before using
  layer thickness for volumes. Bathymetry alone does not establish wet cells.
- scripts/data/data_stats.py filters paired coordinates. Ensure missing values
  decode as NaN before computing statistics. The loss mask does not filter stats.
  appa2/diagnostics/plots.py computes nonperiodic gradients per index step,
  not per metre.
