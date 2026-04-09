# Metadata

## Variable Definitions

### Parcel Identifiers
| Variable | Description | Unit |
|----------|-------------|------|
| `OBJECTID` | Parcel unique identifier | — |
| `area` | Parcel area | m² |
| `Shape_Length` | Parcel perimeter | m |
| `Shape_Area` | Parcel geometry area | m² |

### Intrinsic Parcel Attributes
| Variable | Description | Data Source |
|----------|-------------|-------------|
| `FAR` | Floor Area Ratio | 3D-GloBFP (2020) |
| `BLP` | Benchmark Land Price | Hangzhou Bureau of Land and Resources |
| `NTL_2022`, `NTL_2023` | Nighttime Light Intensity | VIIRS |
| `LSI` | Landscape Shape Index | Fragstats |

### Surrounding Environmental Attributes
| Variable | Description | Data Source |
|----------|-------------|-------------|
| `RIM_2022`, `RIM_2023` | Residential & Industrial Land Use Mix | Amap POI |
| `NDC_2022`, `NDC_2023` | Network Distance to Regional Centers | OSM |
| `RBC_2022`, `RBC_2023` | Road Betweenness Centrality | OSM + Gephi |
| `IKD_2022`, `IKD_2023` | Infrastructure POI Kernel Density | Amap POI |

### Inefficiency and Model Outputs
| Variable | Description |
|----------|-------------|
| `inefficiency_indicator` | Ground-truth inefficiency derived from Xiaoshan District government's 2022/2023 "Benefit-per-Mu" Comprehensive Evaluation (Class D enterprise kernel density) |
| `inefficiency_indicator_NATURAL_BREAKS` | Reclassified into 10 levels (Natural Breaks) |
| `inefficiency_indicator_Z_SCORE` | Z-score standardized |
| `segment_id` | Inefficiency pattern assignment (S1–S4) |
| `Y_PRE_Z_SCORE` | Model-predicted inefficiency score |
| `AHP_score_Z_SCORE` | AHP-based inefficiency score |

---

*All indicator variables are reclassified using Natural Breaks (10 levels). Suffixes `_2022` and `_2023` denote year-specific measurements.*
