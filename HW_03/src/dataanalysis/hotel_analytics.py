from __future__ import annotations

import csv
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

HOTEL_CAPACITY = 300
CALENDAR_START = "2022-01-01"
CALENDAR_END = "2026-12-12"
MONTHS = list(range(1, 13))
ENRICHED_DIRECTORY = "enriched_bookings.parquet"
RESULT_FILES = {
    "query_1": (
        "monthly_avg_nights.csv",
        "rolling_3m_avg_nights.csv",
        "extreme_avg_nights.csv",
        "avg_nights_by_room_type.csv",
    ),
    "query_2": ("top_3_cancellation_months_2025.csv",),
    "query_3": (
        "monthly_avg_lead_time.csv",
        "lead_time_by_market_segment.csv",
    ),
    "query_4": (
        "monthly_avg_revenue.csv",
        "avg_revenue_pivot.csv",
    ),
    "query_5": (
        "repeated_guests_summary.csv",
        "top_5_repeated_guest_bookings.csv",
        "top_5_revenue_comparison.csv",
    ),
    "query_6": (
        "daily_occupancy.csv",
        "occupancy_summary.csv",
        "occupancy_extremes.csv",
    ),
}


@contextmanager
def spark_session(app_name: str) -> Iterator[SparkSession]:
    spark = (
        SparkSession.builder.master(os.getenv("HOTEL_SPARK_MASTER", "local[2]"))
        .appName(app_name)
        .config("spark.driver.host", os.getenv("HOTEL_SPARK_BIND_ADDRESS", "127.0.0.1"))
        .config("spark.driver.bindAddress", os.getenv("HOTEL_SPARK_BIND_ADDRESS", "127.0.0.1"))
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", os.getenv("HOTEL_SPARK_SHUFFLE_PARTITIONS", "8"))
        .getOrCreate()
    )
    try:
        yield spark
    finally:
        spark.stop()


def prepare_data(spark: SparkSession, data_dir: str | Path, run_dir: str | Path) -> None:
    data_path = Path(data_dir)
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)

    def read_csv(name: str) -> DataFrame:
        return (
            spark.read.option("header", True)
            .option("inferSchema", True)
            .csv(str(data_path / f"{name}.csv"))
        )

    enriched = (
        read_csv("bookings")
        .join(read_csv("clients"), on="client_ID", how="left")
        .join(read_csv("meal_plans"), on="meal_plan_id", how="left")
        .join(read_csv("room_types"), on="room_type_id", how="left")
        .withColumn("total_nights", F.col("weekend_nights") + F.col("week_nights"))
        .withColumn("booking_date", F.make_date("year", "month", F.col("date")))
        .withColumn("checkin_date", F.date_add("booking_date", F.col("lead_time")))
        .withColumn("checkout_date", F.date_add("checkin_date", F.col("total_nights")))
        .withColumn("total_guests", F.col("n_adults") + F.col("n_children"))
        .withColumn(
            "meal_cost_per_night",
            F.col("n_adults") * F.col("price_per_adult")
            + F.col("n_children") * F.col("price_per_child"),
        )
        .withColumn(
            "total_revenue",
            F.round(
                F.col("avg_room_price") * F.col("total_nights")
                + F.col("meal_cost_per_night") * F.col("total_nights")
                + F.col("car_parking_space") * F.col("total_nights"),
                2,
            ),
        )
        .withColumn("is_canceled", F.when(F.col("status") == "Canceled", 1).otherwise(0))
        .withColumn(
            "is_not_canceled",
            F.when(F.col("status") == "Not_Canceled", 1).otherwise(0),
        )
        .withColumn("year_month", F.date_format("booking_date", "yyyy-MM"))
    )
    enriched.write.mode("overwrite").parquet(str(run_path / ENRICHED_DIRECTORY))


def query_1(spark: SparkSession, run_dir: str | Path) -> None:
    output_dir = Path(run_dir) / "query_1"
    confirmed = _read_enriched(spark, run_dir).filter(F.col("is_not_canceled") == 1)
    monthly = confirmed.groupBy("year", "month").agg(
        F.avg("total_nights").alias("avg_nights"),
        F.count("*").alias("bookings_count"),
    )

    _write_csv(
        monthly.withColumn("avg_nights", F.round("avg_nights", 4)).orderBy("year", "month"),
        output_dir / "monthly_avg_nights.csv",
    )

    rolling_window = (
        Window.partitionBy("year").orderBy("month").rowsBetween(-2, Window.currentRow)
    )
    rolling = (
        monthly.withColumn(
            "rolling_3m_avg_nights",
            F.round(F.avg("avg_nights").over(rolling_window), 4),
        )
        .withColumn("months_in_window", F.count("*").over(rolling_window))
        .withColumn("avg_nights", F.round("avg_nights", 4))
        .orderBy("year", "month")
    )
    _write_csv(rolling, output_dir / "rolling_3m_avg_nights.csv")

    min_rank = Window.orderBy(F.col("avg_nights").asc())
    max_rank = Window.orderBy(F.col("avg_nights").desc())
    minima = monthly.withColumn("_rank", F.dense_rank().over(min_rank)).filter(
        F.col("_rank") == 1
    )
    maxima = monthly.withColumn("_rank", F.dense_rank().over(max_rank)).filter(
        F.col("_rank") == 1
    )
    extremes = minima.select(
        F.lit("MIN").alias("extreme"),
        "year",
        "month",
        F.round("avg_nights", 4).alias("avg_nights"),
    ).unionByName(
        maxima.select(
            F.lit("MAX").alias("extreme"),
            "year",
            "month",
            F.round("avg_nights", 4).alias("avg_nights"),
        )
    )
    _write_csv(
        extremes.orderBy(F.when(F.col("extreme") == "MIN", 0).otherwise(1), "year", "month"),
        output_dir / "extreme_avg_nights.csv",
    )

    by_room_type = (
        confirmed.groupBy("room_type_id", "room_type")
        .agg(
            F.round(F.avg("total_nights"), 4).alias("avg_nights"),
            F.count("*").alias("bookings_count"),
        )
        .orderBy("room_type_id")
    )
    _write_csv(by_room_type, output_dir / "avg_nights_by_room_type.csv")


def query_2(spark: SparkSession, run_dir: str | Path) -> None:
    output_dir = Path(run_dir) / "query_2"
    cancellations = (
        _read_enriched(spark, run_dir)
        .filter(F.col("year") == 2025)
        .groupBy("year", "month")
        .agg(
            F.count("*").alias("total_bookings"),
            F.sum("is_canceled").alias("cancellations"),
        )
        .withColumn(
            "cancellation_pct",
            F.round(F.col("cancellations") * 100 / F.col("total_bookings"), 2),
        )
        .orderBy(
            F.col("cancellation_pct").desc(),
            F.col("cancellations").desc(),
            F.col("month").asc(),
        )
        .limit(3)
    )
    _write_csv(cancellations, output_dir / "top_3_cancellation_months_2025.csv")


def query_3(spark: SparkSession, run_dir: str | Path) -> None:
    output_dir = Path(run_dir) / "query_3"
    confirmed = _read_enriched(spark, run_dir).filter(F.col("is_not_canceled") == 1)
    monthly = (
        confirmed.groupBy("year", "month")
        .agg(
            F.round(F.avg("lead_time"), 4).alias("avg_lead_time"),
            F.count("*").alias("bookings_count"),
        )
        .orderBy("year", "month")
    )
    _write_csv(monthly, output_dir / "monthly_avg_lead_time.csv")

    by_segment = (
        confirmed.groupBy("market_segment")
        .agg(
            F.count("*").alias("bookings_count"),
            F.round(F.avg("lead_time"), 4).alias("avg_lead_time"),
            F.percentile_approx("lead_time", 0.5).alias("median_lead_time"),
            F.min("lead_time").alias("min_lead_time"),
            F.max("lead_time").alias("max_lead_time"),
            F.round(F.stddev_samp("lead_time"), 4).alias("stddev_lead_time"),
        )
        .orderBy("market_segment")
    )
    _write_csv(by_segment, output_dir / "lead_time_by_market_segment.csv")


def query_4(spark: SparkSession, run_dir: str | Path) -> None:
    output_dir = Path(run_dir) / "query_4"
    confirmed = _read_enriched(spark, run_dir).filter(F.col("is_not_canceled") == 1)
    monthly = (
        confirmed.groupBy("year", "month")
        .agg(
            F.round(F.avg("total_revenue"), 2).alias("avg_revenue"),
            F.count("*").alias("bookings_count"),
        )
        .orderBy("year", "month")
    )
    _write_csv(monthly, output_dir / "monthly_avg_revenue.csv")

    annual = confirmed.groupBy("year").pivot("month", MONTHS).avg("total_revenue")
    annual_totals = confirmed.groupBy("year").agg(F.avg("total_revenue").alias("TOTAL"))
    annual = annual.join(annual_totals, on="year").withColumn(
        "year", F.col("year").cast("string")
    )

    overall = confirmed.groupBy(F.lit("TOTAL").alias("year")).pivot("month", MONTHS).avg(
        "total_revenue"
    )
    overall_totals = confirmed.agg(F.avg("total_revenue").alias("TOTAL"))
    overall = overall.crossJoin(overall_totals)

    value_columns = [str(month) for month in MONTHS] + ["TOTAL"]
    pivot = annual.unionByName(overall)
    for column in value_columns:
        pivot = pivot.withColumn(column, F.round(F.col(column), 2))
    pivot = pivot.select("year", *value_columns).orderBy(
        F.when(F.col("year") == "TOTAL", 1).otherwise(0),
        "year",
    )
    _write_csv(pivot, output_dir / "avg_revenue_pivot.csv")


def query_5(spark: SparkSession, run_dir: str | Path) -> None:
    output_dir = Path(run_dir) / "query_5"
    enriched = _read_enriched(spark, run_dir)
    repeated = enriched.filter(F.col("repeated_guest") == 1)

    repeated_stats = repeated.agg(
        F.count("*").alias("repeated_bookings"),
        F.sum("total_revenue").alias("repeated_revenue"),
        F.avg("total_revenue").alias("avg_revenue"),
        F.percentile_approx("total_revenue", 0.5).alias("median_revenue"),
        F.min("total_revenue").alias("min_revenue"),
        F.max("total_revenue").alias("max_revenue"),
    )
    all_stats = enriched.agg(
        F.count("*").alias("all_bookings"),
        F.sum("total_revenue").alias("all_revenue"),
    )
    summary = repeated_stats.crossJoin(all_stats).select(
        "repeated_bookings",
        F.round("repeated_revenue", 2).alias("repeated_revenue"),
        "all_bookings",
        F.round("all_revenue", 2).alias("all_revenue"),
        F.round(F.col("repeated_bookings") * 100 / F.col("all_bookings"), 4).alias(
            "booking_share_pct"
        ),
        F.round(F.col("repeated_revenue") * 100 / F.col("all_revenue"), 4).alias(
            "revenue_share_pct"
        ),
    )
    _write_csv(summary, output_dir / "repeated_guests_summary.csv")

    top_bookings = repeated.orderBy(F.col("total_revenue").desc(), F.col("ID").asc()).limit(5)
    top_with_shares = (
        top_bookings.crossJoin(repeated_stats.select("repeated_revenue"))
        .crossJoin(all_stats.select("all_revenue"))
        .select(
            "ID",
            "client_ID",
            "client_name",
            "year_month",
            "checkin_date",
            "checkout_date",
            "room_type",
            "status",
            F.round("total_revenue", 2).alias("total_revenue"),
            F.round(F.col("total_revenue") * 100 / F.col("repeated_revenue"), 4).alias(
                "revenue_share_of_repeated_pct"
            ),
            F.round(F.col("total_revenue") * 100 / F.col("all_revenue"), 4).alias(
                "revenue_share_of_all_pct"
            ),
        )
        .orderBy(F.col("total_revenue").desc(), F.col("ID").asc())
    )
    _write_csv(top_with_shares, output_dir / "top_5_repeated_guest_bookings.csv")

    top_stats = top_bookings.agg(
        F.count("*").alias("bookings_count"),
        F.avg("total_revenue").alias("avg_revenue"),
        F.percentile_approx("total_revenue", 0.5).alias("median_revenue"),
        F.min("total_revenue").alias("min_revenue"),
        F.max("total_revenue").alias("max_revenue"),
    )
    all_comparison = repeated_stats.select(
        F.lit("ALL_REPEATED_GUESTS").alias("scope"),
        F.col("repeated_bookings").alias("bookings_count"),
        "avg_revenue",
        "median_revenue",
        "min_revenue",
        "max_revenue",
    )
    top_comparison = top_stats.select(
        F.lit("TOP_5").alias("scope"),
        "bookings_count",
        "avg_revenue",
        "median_revenue",
        "min_revenue",
        "max_revenue",
    )
    comparison = all_comparison.unionByName(top_comparison)
    for column in ("avg_revenue", "median_revenue", "min_revenue", "max_revenue"):
        comparison = comparison.withColumn(column, F.round(F.col(column), 2))
    _write_csv(
        comparison.orderBy(F.when(F.col("scope") == "TOP_5", 0).otherwise(1)),
        output_dir / "top_5_revenue_comparison.csv",
    )


def query_6(spark: SparkSession, run_dir: str | Path) -> None:
    output_dir = Path(run_dir) / "query_6"
    enriched = _read_enriched(spark, run_dir)
    date_stats = enriched.agg(
        F.min("booking_date").alias("min_booking_date"),
        F.max("booking_date").alias("max_booking_date"),
        F.min("checkin_date").alias("min_checkin_date"),
        F.max("checkin_date").alias("max_checkin_date"),
        F.max("checkout_date").alias("max_checkout_date"),
    )
    calendar = spark.range(1).select(
        F.explode(
            F.sequence(
                F.to_date(F.lit(CALENDAR_START)),
                F.to_date(F.lit(CALENDAR_END)),
                F.expr("interval 1 day"),
            )
        ).alias("date")
    )
    stays = (
        enriched.filter(F.col("is_not_canceled") == 1)
        .select(
            F.explode(
                F.sequence(
                    F.col("checkin_date"),
                    F.date_sub(F.col("checkout_date"), 1),
                    F.expr("interval 1 day"),
                )
            ).alias("date"),
            F.col("total_guests"),
        )
        .groupBy("date")
        .agg(F.sum("total_guests").alias("guests"))
    )
    daily = (
        calendar.join(stays, on="date", how="left")
        .fillna(0, subset=["guests"])
        .withColumn(
            "occupancy_pct",
            F.round(F.col("guests") * 100 / F.lit(HOTEL_CAPACITY), 2),
        )
        .select("date", "guests", "occupancy_pct")
    )
    _write_csv(daily.orderBy("date"), output_dir / "daily_occupancy.csv")

    summary = daily.agg(
        F.count("*").alias("calendar_days"),
        F.round(F.avg("guests"), 4).alias("avg_guests_per_day"),
        F.round(F.avg("occupancy_pct"), 4).alias("avg_occupancy_pct"),
        F.max("guests").alias("max_guests"),
        F.min("guests").alias("min_guests"),
        F.sum(F.when(F.col("guests") == 0, 1).otherwise(0)).alias("empty_days"),
    ).crossJoin(date_stats)
    summary = summary.select(
        F.to_date(F.lit(CALENDAR_START)).alias("calendar_start"),
        F.to_date(F.lit(CALENDAR_END)).alias("calendar_end"),
        "calendar_days",
        "min_booking_date",
        "max_booking_date",
        "min_checkin_date",
        "max_checkin_date",
        "max_checkout_date",
        "avg_guests_per_day",
        "avg_occupancy_pct",
        "max_guests",
        "min_guests",
        "empty_days",
    )
    _write_csv(summary, output_dir / "occupancy_summary.csv")

    top = daily.orderBy(
        F.col("occupancy_pct").desc(), F.col("guests").desc(), F.col("date").asc()
    ).limit(5)
    bottom = (
        daily.filter(F.col("guests") > 0)
        .orderBy(F.col("occupancy_pct").asc(), F.col("guests").asc(), F.col("date").asc())
        .limit(5)
    )
    extremes = top.select(
        F.lit("TOP_5_MAX").alias("group"), "date", "guests", "occupancy_pct"
    ).unionByName(
        bottom.select(
            F.lit("TOP_5_MIN_NONEMPTY").alias("group"), "date", "guests", "occupancy_pct"
        )
    )
    _write_csv(
        extremes.orderBy(
            F.when(F.col("group") == "TOP_5_MAX", 0).otherwise(1),
            F.when(F.col("group") == "TOP_5_MAX", F.col("occupancy_pct")).otherwise(None).desc(),
            F.when(F.col("group") != "TOP_5_MAX", F.col("occupancy_pct")).otherwise(None).asc(),
            "date",
        ),
        output_dir / "occupancy_extremes.csv",
    )


def validate_results(run_dir: str | Path) -> list[str]:
    run_path = Path(run_dir)
    problems = []
    for query_name, filenames in RESULT_FILES.items():
        for filename in filenames:
            path = run_path / query_name / filename
            if not path.is_file():
                problems.append(f"{query_name}: missing result file {filename}")
                continue
            with path.open(encoding="utf-8", newline="") as file:
                reader = csv.reader(file)
                next(reader, None)
                if next(reader, None) is None:
                    problems.append(f"{query_name}: no data rows in {filename}")
    return problems


def _read_enriched(spark: SparkSession, run_dir: str | Path) -> DataFrame:
    return spark.read.parquet(str(Path(run_dir) / ENRICHED_DIRECTORY))


def _write_csv(dataframe: DataFrame, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    rows = dataframe.collect()
    with temporary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(dataframe.columns)
        writer.writerows(rows)
    temporary_path.replace(output_path)
