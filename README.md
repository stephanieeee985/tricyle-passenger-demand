# Tricycle Passenger Demand Dashboard

A Streamlit dashboard for the Capstone 1 proposal:

**Data Mining Tricycle Passenger Demand Patterns Across Selected Areas of Bunawan, Agusan del Sur Using K-Means Clustering**

## Dashboard modules
- Dashboard overview: observation records, passenger counts, trips, and average passengers per record
- Data exploration and filtering
- Passenger demand comparisons by selected area and time period
- K-Means clustering using passenger count and number of tricycle trips
- Cluster profiles and Silhouette Score
- Downloadable filtered records and summary reports

## Run locally
1. Install Python 3.10 or newer.
2. Extract or clone this repository.
3. Open a terminal in the project folder.
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the dashboard:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal (usually `http://localhost:8501`).

## CSV dataset format
Upload a CSV file with these exact column names:

| Column | Description |
|---|---|
| Observation ID | Unique identifier for each observation |
| Date of Observation | Date of the observation |
| Selected Area | Selected observation location in Bunawan |
| Time Period | Morning, Afternoon, or Evening |
| Observation Interval | Duration or interval of observation |
| Passenger Count | Number of passengers observed |
| Number of Tricycle Trips | Number of tricycle trips recorded |

The app cleans invalid dates and missing numeric values. Passenger Count and Number of Tricycle Trips must be numeric and non-negative.

## Important note about demonstration data
If no CSV is uploaded, the dashboard uses randomly generated **demonstration data** so the interface can be tested. It is not actual field data and must not be presented as research findings. Upload your collected and verified observation records for your actual analysis.

The area names in the demo data are examples only. Replace them with the actual selected observation areas in your study.

## Publish on GitHub
1. Sign in to [GitHub](https://github.com/).
2. Click **New repository**.
3. Name it `tricycle-passenger-demand-dashboard`.
4. Set it to **Public** if you want Streamlit Community Cloud to deploy it easily.
5. Create the repository.
6. Upload `app.py`, `requirements.txt`, and `README.md` (or upload the extracted project folder contents).
7. Commit the files.

## Deploy on Streamlit Community Cloud
1. Visit [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** / **Deploy an app**.
3. Select your repository: `tricycle-passenger-demand-dashboard`.
4. Select branch `main`.
5. Set the main file path to `app.py`.
6. Click **Deploy**.
7. Wait for installation and deployment. Streamlit will provide a public dashboard URL.

## Research-method note
The dashboard applies K-Means to the two numerical variables specified in the proposal: Passenger Count and Number of Tricycle Trips. Area and time period are used for filtering and interpretation. Select and justify K based on your research design; use the Elbow Method and Silhouette Score when evaluating candidate cluster counts. The current interface lets the user select K and reports a Silhouette Score for the selected K.
