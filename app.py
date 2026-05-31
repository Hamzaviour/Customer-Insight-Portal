import os
from flask import Flask, jsonify, request
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.regression import LinearRegression
from pyspark.ml.feature import VectorAssembler

# --- 1. DATA ACQUISITION ---
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_file = os.path.join(script_dir, "E-Commerce Customer Behavior & Sales 2020–2026.csv")

if not os.path.exists(csv_file):
    import kagglehub
    path = kagglehub.dataset_download("meruvakodandasuraj/e-commerce-customer-behavior-and-sales-20202026")
    _csvs = sorted(f for f in os.listdir(path) if f.lower().endswith(".csv"))
    _orderish = [f for f in _csvs if "order" in f.lower()]
    _csv_name = _orderish[0] if _orderish else _csvs[0]
    csv_file = os.path.join(path, _csv_name)

# --- 2. SPARK INITIALIZATION ---
# Conservative settings for low-RAM / small Windows page file (avoids JVM mmap failures)
spark = SparkSession.builder \
    .appName("ECommerceAnalytics") \
    .master("local[1]") \
    .config("spark.driver.memory", "512m") \
    .config("spark.driver.maxResultSize", "256m") \
    .config("spark.sql.shuffle.partitions", "4") \
    .config(
        "spark.driver.extraJavaOptions",
        "-XX:+UseSerialGC -XX:CompressedClassSpaceSize=64m",
    ) \
    .getOrCreate()

app = Flask(__name__)


def get_processed_data():
    df = spark.read.csv(csv_file, header=True, inferSchema=True)
    # Clean column names (remove spaces/dots for SQL compatibility)
    for col in df.columns:
        df = df.withColumnRenamed(col, col.replace(" ", "_").replace("(", "").replace(")", ""))
    df.createOrReplaceTempView("sales_data")
    return df


# --- 3. FLASK ENDPOINTS ---

@app.route('/')
def home():
    return jsonify({
        "status": "online",
        "message": "Flask + Spark SQL + MLlib API is running",
        "endpoints": ["/api/stats", "/api/top-customers", "/api/predict"]
    })


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Requirement: Data processing using Spark SQL (Aggregations)"""
    get_processed_data()
    # SQL Query for high-level metrics
    stats = spark.sql("""
        SELECT
            category AS Category,
            ROUND(SUM(total_amount_usd), 2) AS Total_Revenue,
            COUNT(*) AS Transaction_Count
        FROM sales_data
        GROUP BY category
    """).collect()

    return jsonify([row.asDict() for row in stats])


@app.route('/api/top-customers', methods=['GET'])
def top_customers():
    """Requirement: Data processing using Spark SQL (Filtering/Grouping)"""
    get_processed_data()
    # Find customers with more than 5 purchases
    top_users = spark.sql("""
        SELECT
            customer_id AS Customer_ID,
            COUNT(*) AS Orders,
            SUM(total_amount_usd) AS Spend
        FROM sales_data
        GROUP BY customer_id
        HAVING COUNT(*) > 5
        ORDER BY Spend DESC
        LIMIT 10
    """).collect()

    return jsonify([row.asDict() for row in top_users])


@app.route('/api/predict', methods=['GET'])
def predict_spend():
    """Requirement: Spark MLlib Integration (Regression)"""
    df = get_processed_data()

    # Feature Engineering: predict order total from quantity and unit price (dataset: snake_case cols)
    assembler = VectorAssembler(
        inputCols=["quantity", "unit_price_usd"],
        outputCol="features",
    )
    data = assembler.transform(df).select("features", F.col("total_amount_usd").alias("label"))

    # Train/Test Split
    train_data, test_data = data.randomSplit([0.8, 0.2])

    # MLlib Linear Regression
    lr = LinearRegression(featuresCol="features", labelCol="label")
    model = lr.fit(train_data)

    # Get model summary
    training_summary = model.summary

    return jsonify({
        "model": "Linear Regression",
        "r2_score": training_summary.r2,
        "root_mean_squared_error": training_summary.rootMeanSquaredError,
        "message": "Model trained successfully on live Spark session."
    })


if __name__ == '__main__':
    # use_reloader=False: avoids a second Spark JVM on reload; port 5001 if 5000 is taken
    app.run(debug=True, host="0.0.0.0", port=5001, use_reloader=False)
