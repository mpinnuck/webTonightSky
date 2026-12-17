# TonightSky

Welcome to **TonightSky**, your companion for planning astronomical observations. This guide will help you navigate the app's features and use it effectively.

Want to try it out right away? Visit: https://app.microconcepts.com.au/tonightsky/

---

## Introduction
TonightSky helps users calculate Local Sidereal Time (LST), list astronomical objects based on specified criteria, visualize altitude graphs for observing targets, and rank the current object list for imaging suitability with **Tonight's Best**.

Storage model: user settings and profile/config data are stored in the browser (localStorage/sessionStorage), not in a server-side user database. This avoids needing account/user-management software and dedicated per-user server storage.

---

## Features
- **Settings Configuration**:
  - **Latitude & Longitude**: Specify your observation location's coordinates.
  - **Timezone**: Choose your local timezone for accurate calculations.
  - **Date and Local Time**: Enter the desired date and time for observations.
  - **Filter Query**: Perform SQL-like queries on the object list.
  - **Catalog Selection**: Choose catalogs (e.g., Messier, NGC, IC) for your object search.
- **Equipment Profiles**: Create, edit, import, export, and select imaging equipment profiles for Tonight's Best.
- **Horizon Profiles**: Create, edit, import, export, and select custom horizon profiles for local obstruction modeling.
- **Object List**:
  - View astronomical objects matching your criteria in a sortable table.
  - Double-click a row to open an external astronomy reference site.
  - Click an **Altitude** cell or right-click a row to display an altitude graph.
- **Altitude Graph**:
  - Visualize the altitude of an object over time.
  - Plot the selected horizon profile on the graph when one is selected.
  - Mark key events such as sunset, sunrise, and transit.
  - Highlight the visible period in green.
- **Tonight's Best Ranking**:
  - Rank the already-filtered object list for imaging suitability instead of only returning catalog order.
  - Require a selected equipment profile (focal length, aperture, sensor width and height).
  - Use an optional selected horizon profile; if none is selected, the server default horizon is used.
  - Add two result columns: **Score** and **Shooting Time**.

---

## How to Use

### 1. Configure Settings
1. Enter your **latitude** and **longitude**.
2. Choose your **timezone**.
3. Set the **date** and **local time**.

### 2. Apply Filters
- Use the **Filter Query** field to narrow down objects. Example queries:
  - `altitude > 50 and relative tt < 03 and direction = south`
  - `magnitude < 5 and type = galaxy`
  - `transit time > '21:00' and altitude > 30`
  - `catalog = messier and magnitude < 6`
  - `before/after = before and altitude < 20`
  - `(type = Globular Cluster or type = Planetary Nebula) and magnitude < 8`

### 3. List Objects
- Click **List Objects** to display objects that match your criteria in a table.

### 4. Interact with the Table
- Click on column headers to sort the table.
- Click an **Altitude** cell or right-click a row to open the graph modal.
- Double-click a row to open an external astronomy reference page.

### 5. View Altitude Graph
- The graph shows:
  - **Transit Time**: The moment the object is at its highest altitude.
  - **Selected Horizon Overlay**: If a horizon profile is selected, its horizon line is plotted on the chart.
  - **Visible Period**: Highlighted in green, indicating when the object is above the horizon.
  - **Sunset, Sunrise, and Other Events**: Marked with vertical lines.

### 6. Manage Profiles
1. Use **Manage Profiles** to add, rename, delete, import, or export equipment profiles.
2. Use **Manage Horizon Profiles** to add, rename, delete, import, or export horizon profiles.
3. Select the active profile(s) from the profile dropdowns before listing objects or running ranking.

### 7. Use Tonight's Best
1. Select or create an **Equipment Profile**.
2. Optionally select a **Horizon Profile**.
3. Set your normal filters (catalog checkboxes and filter query).
4. Click **Tonight's Best**.

The app sends a normal `/api/list_objects` request with `tonights_best: true`, plus:
- `equipment`: focal length, aperture, sensor width, sensor height.
- `horizon_points` (optional): selected custom horizon profile points.

The server then:
1. Builds the normal eligible set first (catalog selection, query filter, and `altitude >= 0` at the requested local time).
2. Computes tonight's astronomical dusk and dawn for the observer location.
3. Scores each eligible object.
4. Returns the same rows, re-ordered by descending composite score, with `Score` and `Shooting Time` populated.

---

## Tonight's Best Scoring Logic

Tonight's Best uses a composite score with one important design choice: **size fit is a gate multiplier**.

Composite score:

`composite = size_score * (0.5 * brightness_score + (1/3) * time_score + (1/6) * moon_score)`

### 1. Size Score (Gate)
- Parses `Size` as either a single value (`12.9`) or `WxH` (`6.0x4.0`) in arcminutes.
- For two-axis sizes, uses the larger of major-axis/frame-long-axis and
  minor-axis/frame-short-axis fill, assuming the object can be aligned with
  the frame. For a single size, only the major-axis fill is known.
- Piecewise behavior:
  - Below 40% fill: score `(fill_fraction / 0.4)^2`.
  - Between 40% and 90% fill: score `1.0`.
  - Above 90% and below 100%: score `((1 - fill_fraction) / 0.1)^2`
    (0.25 at 95%).
  - At or above 100% fill: score `0.0`.
- Unknown or unparsable size uses type-aware fallback values.
- Catalog sizes can omit faint outer nebulosity; scoring cannot detect that
  an object's actual extent is larger than its catalog entry.

### 2. Brightness Score
- Magnitude is normalized to `[0, 1]` between:
  - `MAG_BRIGHT = 4.0` -> score `1.0`
  - `MAG_FAINT = 14.0` -> score `0.0`
- Unknown magnitude defaults to `0.5`.

### 3. Time Score (Best Shooting Window)
- Builds sample times from astronomical dusk to dawn.
- Uses a 10-minute sampling interval by default.
- Samples are scanned for the longest continuous run where the object is above the local horizon.
- `Shooting Time` is this best run length in minutes, displayed as HH:MM style.
- Time score is based on the run length relative to the full darkness window, with a small tiebreak term for peak clearance.

### 4. Moon Score
- If Moon is below horizon: `1.0`.
- Otherwise, the score drops with increasing moon brightness and decreasing separation from the target.

### Sampling Notes
- A 10-minute interval is a performance/precision tradeoff.
- Short near-horizon windows can be slightly undercounted at coarse sampling.
- Moving to 5-minute sampling improves precision for short windows at roughly 2x coordinate-transform cost.

---

## Keyboard Shortcuts
- Press **Enter** to list objects.
- Click the **Help (?)** button for additional guidance.

---

## Tips & Notes
- Large catalogs (e.g., 10,000 objects) may take 60+ seconds to load.
- Objects with negative altitude at the specified time are excluded.
- Double-clicking a row opens the object's reference page.
- Times between 00:00 and 11:59 are treated as the morning of the next day.
- The "Object Count" label updates dynamically as objects are loaded into the table.

---

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/mpinnuck/webTonightSky.git
   cd TonightSky
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

### Run Locally

From the project directory, activate the virtual environment and start Flask:

```bash
source venv/bin/activate
flask --app wsTonightSky run --host 127.0.0.1 --port 5000
```

Then open [http://127.0.0.1:5000/app/index.html](http://127.0.0.1:5000/app/index.html)
in your browser. The shorter URL [http://127.0.0.1:5000/app](http://127.0.0.1:5000/app)
also redirects to the app.

### Deploy to Cloud Server

Use [`deploy.sh`](deploy.sh) from the project directory to sync the local
application files to the cloud server configured in the script:

```bash
./deploy.sh --dry-run  # Preview the changes
./deploy.sh           # Apply the sync
./deploy.sh --restart # Sync, then restart the TonightSky service
```

`make deploy-restart` also syncs and restarts. Restarting requires sudo
permission on the server and may prompt for the remote user's password.
Combining `--dry-run --restart` previews the sync without restarting.

Before deploying, check that the SSH key, remote host, and destination in the
script match your server, and that `rsync` is installed locally and remotely.
The sync uses `rsync --delete`, so files at the destination that are absent
from the local project may be removed.

### Optional Server Horizon File

Tonight's Best can use a server-wide horizon file at `data/horizon.hrz` when
no custom horizon profile is selected. The repository includes
[`data/horizon.example.hrz`](data/horizon.example.hrz) as a small example. To
use it, copy it to the configured filename:

```bash
cp data/horizon.example.hrz data/horizon.hrz
```

The `.hrz` format has an optional comment, then a point count followed by one
`azimuth altitude` pair per line, in degrees. Azimuth is measured clockwise
from north; altitude is above the horizon. Replace the example points with
measurements of your local skyline. The example file is not loaded
automatically. This server-wide file is separate from horizon profiles
managed or imported in the app.

## Issues
- Query OR logic is still a TODO.
