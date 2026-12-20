from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG
from airflow.sdk.exceptions import AirflowFailException
from airflow.task.trigger_rule import TriggerRule
from airflow.utils.state import State

from dataanalysis import hotel_analytics as analytics

LOGGER = logging.getLogger("airflow.task")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("HOTEL_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_DIR = Path(os.getenv("HOTEL_OUTPUT_DIR", PROJECT_ROOT / "output"))
QUERY_FUNCTIONS = {
    1: analytics.query_1,
    2: analytics.query_2,
    3: analytics.query_3,
    4: analytics.query_4,
    5: analytics.query_5,
    6: analytics.query_6,
}


def prepare_task(**context) -> None:
    with analytics.spark_session("hotel-prepare-data") as spark:
        analytics.prepare_data(spark, DATA_DIR, _run_dir(context))


def query_task(query_number: int, **context) -> None:
    with analytics.spark_session(f"hotel-query-{query_number}") as spark:
        QUERY_FUNCTIONS[query_number](spark, _run_dir(context))


def validate_task(**context) -> None:
    problems = analytics.validate_results(_run_dir(context))
    if problems:
        for problem in problems:
            LOGGER.error("Result validation: %s", problem)
        raise AirflowFailException("DAG failed result validation:\n" + "\n".join(problems))
    LOGGER.info("All six analytical queries returned non-empty results.")


def status_task(**context) -> None:
    task_instance = context["task_instance"]
    dag_run = context["dag_run"]
    states_by_run = task_instance.get_task_states(
        dag_id=dag_run.dag_id,
        run_ids=[dag_run.run_id],
    )
    task_states = states_by_run.get(dag_run.run_id, {})
    task_states.pop(task_instance.task_id, None)
    unsuccessful = {
        task_id: state for task_id, state in task_states.items() if state != State.SUCCESS
    }
    if unsuccessful:
        details = ", ".join(
            f"{task_id}={state}" for task_id, state in sorted(unsuccessful.items())
        )
        message = f"DAG hotel_bookings_analytics failed. Unsuccessful tasks: {details}"
        LOGGER.error(message)
        raise AirflowFailException(message)
    LOGGER.info(
        "DAG hotel_bookings_analytics completed successfully: all required tasks succeeded."
    )


def _run_dir(context) -> Path:
    return OUTPUT_DIR / context["ds"]


with DAG(
    dag_id="hotel_bookings_analytics",
    description="Daily hotel booking enrichment and analytics with PySpark",
    schedule="@daily",
    start_date=datetime(2022, 1, 1),
    catchup=False,
    max_active_tasks=6,
    default_args={"owner": "airflow", "retries": 0},
    tags=["mipt", "pyspark", "hotel"],
) as dag:
    prepare = PythonOperator(
        task_id="prepare_data",
        python_callable=prepare_task,
    )
    queries = [
        PythonOperator(
            task_id=f"query_{query_number}",
            python_callable=query_task,
            op_kwargs={"query_number": query_number},
        )
        for query_number in QUERY_FUNCTIONS
    ]
    validate = PythonOperator(
        task_id="validate_results",
        python_callable=validate_task,
        trigger_rule=TriggerRule.ALL_DONE,
    )
    status = PythonOperator(
        task_id="report_status",
        python_callable=status_task,
        trigger_rule=TriggerRule.ALL_DONE,
    )

    prepare >> queries
    validate.set_upstream(queries)
    validate >> status
