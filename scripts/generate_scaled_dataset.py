from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder
         .master("local[*]")
         .appName("Dataset-Grande")
         .config("spark.driver.memory", "6g")
         .getOrCreate())


FATOR = 50	
BASE = "dados" 
rep = spark.range(FATOR).withColumnRenamed("id", "rep")

def sufixo(col):
    return F.concat_ws("_", F.col(col), F.col("rep").cast("string"))

customers = spark.read.csv(f"{BASE}/raw/olist_customers_dataset.csv", header=True, inferSchema=True)
orders    = spark.read.csv(f"{BASE}/raw/olist_orders_dataset.csv", header=True, inferSchema=True)
payments  = spark.read.csv(f"{BASE}/raw/olist_order_payments_dataset.csv", header=True, inferSchema=True)

customers_g = (customers.crossJoin(rep)
    .withColumn("customer_id", sufixo("customer_id"))
    .withColumn("customer_unique_id", sufixo("customer_unique_id"))
    .drop("rep"))

orders_g = (orders.crossJoin(rep)
    .withColumn("order_id", sufixo("order_id"))
    .withColumn("customer_id", sufixo("customer_id"))
    .drop("rep"))

payments_g = (payments.crossJoin(rep)
    .withColumn("order_id", sufixo("order_id"))
    .withColumn("payment_value",
                F.round(F.col("payment_value") * (0.8 + 0.4 * F.rand(seed=42)), 2))
    .drop("rep"))

customers_g.write.mode("overwrite").parquet(f"{BASE}/grande/customers")
orders_g.write.mode("overwrite").parquet(f"{BASE}/grande/orders")
payments_g.write.mode("overwrite").parquet(f"{BASE}/grande/payments")

spark.stop()