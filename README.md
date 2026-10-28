# Bike Activity Classifier

Machine learning classifier for automated bike prediction from GPS trajectories using movement kinematics and Uber H3 spatial tokens.

## Target Disciplines & Bicycle Mapping

The model classifies activities into 3 primary cycling disciplines:

| Target Class | Discipline | Mapped Gear in Raw Manifest | Notes |
| :--- | :--- | :--- | :--- |
| `lux_slx` | **Mountain Biking** | `Lux SLX`, `Hardtail` | **Note on Hardtail**: The older Hardtail was retired and upgraded to the full-suspension Canyon Lux SLX. All historical Hardtail rides are intentionally merged into `lux_slx` because they share identical trail networks, forest geography, and mountain bike climbing physics. |
| `canyon` | **Road Cycling** | `Canyon`, `ROAD` | Canyon Endurace road bike on paved roads. |
| `commute` | **City / Commuting** | `Commute` | Urban utility cycling, errands, and commuting with street stoplights. |

## Configuration
See [`config/bike_config.json`](config/bike_config.json) for mapping and target class configurations.
