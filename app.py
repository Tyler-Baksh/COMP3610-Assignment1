import streamlit as st
import pandas as pd
import polars as pl
import os
import urllib.request
import duckdb
import plotly.express as px

st.set_page_config(
    page_title='NYC Yellow Taxi Dashboard',
    page_icon='taxi',
    layout='wide'
)

st.title('NYC Yellow Taxi Trip Dashboard')

st.markdown("""
This dashboard explores NYC yellow taxi trip data from January 2024.
Use the filters in the sidebar to change the data and hour range, as well as, the payment type.
All visualization will be automatically updated.
""")

st.sidebar.header('Filters')

date_min = pd.Timestamp("2024-01-01")
date_max = pd.Timestamp("2024-01-31")
date_range = st.sidebar.date_input(
    "Date Range",
    value=(date_min, date_max),
    min_value=date_min,
    max_value=date_max
)

hour_range = st.sidebar.slider("Hour of Day", min_value=0, max_value=23, value=(0, 23))

payment_labels = {1: "Credit Card", 2: "Cash", 3: "No Charge", 4: "Dispute", 5: "Unknown"}
payment_options = list(payment_labels.values())
selected_payments = st.sidebar.multiselect(
    "Payment Type",
    options=payment_options,
    default=payment_options
)
selected_payment_codes = [k for k, v in payment_labels.items() if v in selected_payments]
payment_codes_str = ", ".join(str(c) for c in selected_payment_codes) if selected_payment_codes else "NULL"

if not selected_payment_codes:
    st.warning("Please select at least one payment type.")
    st.stop()

date_start = date_range[0] if len(date_range) == 2 else date_min
date_end   = date_range[1] if len(date_range) == 2 else date_max

where_clause = f"""
    WHERE DATE(tpep_pickup_datetime) BETWEEN '{date_start}' AND '{date_end}'
      AND pickup_hour BETWEEN {hour_range[0]} AND {hour_range[1]}
      AND payment_type IN ({payment_codes_str})
"""

@st.cache_data
def load_data():
    os.makedirs("data/raw/", exist_ok=True)

    urllib.request.urlretrieve(
        "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet",
        "data/raw/yellow_tripdata_2024-01.parquet"
    )

    urllib.request.urlretrieve(
        "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv",
        "data/raw/taxi_zone_lookup.csv"
    )

    df_polars = pl.read_parquet("data/raw/yellow_tripdata_2024-01.parquet")
    
    try:

        #Checks if expected columns are in data set
        expected_columns = {
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "PULocationID",
            "DOLocationID",
            "passenger_count",
            "trip_distance",
            "fare_amount",
            "tip_amount",
            "total_amount",
            "payment_type"
        }
        all_columns = set(df_polars.columns)

        if not expected_columns.issubset(all_columns):
            raise ValueError(f"Missing expected columns.")

        #Checks if data columns are valid datetime types
        date_columns = ["tpep_pickup_datetime", "tpep_dropoff_datetime"]

        for column in date_columns:
            if not isinstance(df_polars.schema[column], pl.datatypes.Datetime):
                raise TypeError(f"Column '{column}' is not a valid Datetime type.")

    except Exception as e:
        print(f"Validation failed: {e}")

    critical_columns = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "PULocationID",
        "DOLocationID",
        "fare_amount"
    ]

    #Removes rows containing null values in the critical columns
    df_no_nulls = df_polars.drop_nulls(subset=critical_columns)

    #Removes rows with invalid trip_distance and fare_amount values
    df_valid = df_no_nulls.filter(
        (pl.col("trip_distance") > 0) &
        (pl.col("fare_amount") >= 0) &
        (pl.col("fare_amount") <= 500)
    )

    #Remove rows with invalid dropoff times
    df_valid_time = df_valid.filter(
        pl.col("tpep_dropoff_datetime") >= pl.col("tpep_pickup_datetime")
    )

    enriched = df_valid_time.with_columns([
        ((pl.col('tpep_dropoff_datetime') - pl.col('tpep_pickup_datetime'))
        .dt.total_seconds() / 60).alias('trip_duration_minutes')
    ])

    enriched = enriched.with_columns([
        pl.when(pl.col('trip_duration_minutes') > 0)
            .then(pl.col('trip_distance') / (pl.col('trip_duration_minutes') / 60))
            .otherwise(None)
            .alias('trip_speed_mph'),
        pl.col('tpep_pickup_datetime').dt.hour().alias('pickup_hour'),
        pl.col('tpep_pickup_datetime').dt.strftime("%A")
            .alias('pickup_day_of_week')
    ])

    os.makedirs("data/processed/", exist_ok=True)
    enriched.write_parquet('data/processed/yellow_tripdata_2024-01_cleaned.parquet')

    return enriched

df_polars = load_data()

#display key metrics
# Display key metrics
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric('Total Trips', f'{len(df_polars):,}')
col2.metric('Avg Fare', f'${df_polars["fare_amount"].mean():.2f}')
col3.metric('Total Revenue', f'{df_polars["total_amount"].sum():,.2f}')
col4.metric('Avg Distance', f'{df_polars["trip_distance"].mean():.2f} mi')
col5.metric('Avg Duration', f'{df_polars["trip_duration_minutes"].mean():.2f} min')

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    'Top 10 Pickup Zones',
    'Average Fare by Hour of Day',
    'Distribution of Trip Distances',
    'Payment Types',
    'Trips by Day of Week and Hour'
])

@st.cache_resource
def get_connection():
    con = duckdb.connect()
    con.execute("""
        CREATE OR REPLACE TABLE trips AS
        SELECT * FROM 'data/processed/yellow_tripdata_2024-01_cleaned.parquet'
    """)
    con.execute("""
        CREATE OR REPLACE TABLE zones AS
        SELECT * FROM 'data/raw/taxi_zone_lookup.csv'
    """)
    return con

con = get_connection()

with tab1:
    st.subheader('Top 10 Pickup Zone by Trip Count')

    top_pickup_zones = con.execute(f'''
        SELECT
            z.Zone,
            COUNT(*) AS total_trips
        FROM trips t          
        JOIN zones z
            ON t.PULocationID = z.LocationID
        {where_clause}
        GROUP BY z.Zone
        ORDER BY total_trips DESC
        LIMIT 10;
    ''').fetchdf()

    bar_chart = px.bar(
        top_pickup_zones,
        x="Zone",
        y="total_trips",
        labels={"Zone": "Pickup Zone", "total_trips": "Trip Count"},
        color="total_trips",
        color_continuous_scale="Blues",
        title="Top 10 Pickup Zones by Trip Count"
    )
    bar_chart.update_layout()
    st.plotly_chart(bar_chart, use_container_width=True)

    st.markdown('''
    JFK Airport, Upper East Side South, and Midtown Center are the top 3 most popular pickup zones for yellow taxi trips January 2024.
    This suggests that airports and affluent areas generate the most demand. The case for airports ia also observed with LaGuardia Airport
    appearing in the top 10.
    ''')

with tab2:
    st.subheader('Average Fare by Hour of Day')

    average_fare_amount = con.execute(f'''
        SELECT
            pickup_hour,
            AVG(fare_amount) AS avg_fare
        FROM trips
        {where_clause}
        GROUP BY pickup_hour
    ''').fetchdf()

    line_chart = px.line(
        average_fare_amount,
        x="pickup_hour",
        y="avg_fare",
        markers=True,
        labels={"pickup_hour": "Hour of Day", "avg_fare": "Average Fare ($)"},
        title="Average Fare Amount by Hour of Day"
    )
    line_chart.update_xaxes(tickmode="linear", dtick=1)
    st.plotly_chart(line_chart, use_container_width=True)   

    st.markdown('''
    The highest peak is at 5am which may be due to early morning airport trips. Fares are at their lowest at 2 am which may be due to lower
    demand, as well as, possibly shorter trips. 
    ''')

with tab3:
    st.subheader('Distribution of Trip Distances')

    distances = con.execute(f"""
        SELECT trip_distance
        FROM trips
        {where_clause}
        AND trip_distance < 25
    """).fetchdf()

    histogram = px.histogram(
        distances,
        x="trip_distance",
        nbins=30,
        labels={"trip_distance": "Trip Distance (miles)"},
        title="Distribution of Trip Distances",
        color_discrete_sequence=["steelblue"]
    )
    histogram.update_layout(bargap=0.05)
    st.plotly_chart(histogram, use_container_width=True)

    st.markdown('''
    The distribution is heavily right-skewed with the majority of trips being under 5 miles. This suggests the yellow taxis are primarily
    used for short trips within the city.
    ''')

with tab4:
    st.subheader('Breakdown of Payment Types')

    percentage_payment_types = con.execute(f'''
        SELECT
            payment_type,
            COUNT(*) AS trip_count,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS percentage_of_trips
        FROM trips
        {where_clause}
        GROUP BY payment_type
        ORDER BY payment_type;
    ''').fetchdf()

    payment_map = {1: "Credit Card", 2: "Cash", 3: "No Charge", 4: "Dispute", 5: "Unknown"}

    percentage_payment_types["payment_label"] = percentage_payment_types["payment_type"].map(payment_map).fillna("Other")

    pie_chart = px.pie(
        percentage_payment_types,
        names="payment_label",
        values="percentage_of_trips",
        title="Payment Type Breakdown",
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    pie_chart.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(pie_chart, use_container_width=True)
    st.markdown('''
    Credit card payments account for the overwhelming majority of payments. This reflects the regulations requiring credit card payment
    options in yellow taxis, as well as, the preference for cashless payments in NYC. Cash payments are a distant second and may be more common
    for shorter trips or among certain demographics.
    ''')

with tab5:
    st.subheader('Trips by Day of Week and Hour')

    heatmap_data = con.execute(f"""
        SELECT
            pickup_day_of_week,
            pickup_hour,
            COUNT(*) AS trip_count
        FROM trips
        {where_clause}
        GROUP BY pickup_day_of_week, pickup_hour
    """).fetchdf()

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    heatmap_pivot = heatmap_data.pivot(index="pickup_day_of_week", columns="pickup_hour", values="trip_count").reindex(day_order)

    heatmap = px.imshow(
        heatmap_pivot,
        labels={"x": "Hour of Day", "y": "Day of Week", "color": "Trip Count"},
        title="Trips by Day of Week and Hour",
        color_continuous_scale="YlOrRd",
        aspect="auto"
    )
    st.plotly_chart(heatmap, use_container_width=True)
    st.markdown('''
    The darkest cells are concentrated on Tuesday, Wednesday and Thursday from hours 17 to 19. This suggests that demand is strongest
    mid-week after work. The demand on Sunday is the lowest with trips being more evenly distributed throughout the day, which reflects
    less commuting to and from work and school. 
    ''')