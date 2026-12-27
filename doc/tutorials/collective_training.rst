Training with a Custom Worker Launcher
======================================

If you already have a scheduler, you can use the XGBoost collective API to train
one model across its workers. The scheduler places the tasks and supplies their
data. The tracker assigns ranks and helps workers discover one another. Workers
then exchange data directly. The tracker does not distribute the training rows.

The example below trains a small CPU model on two local processes. Each worker
owns a different number of rows. Before training, an all-reduce checks that both
workers see the same global row count. This gives you a way to test the
communicator independently of training.

.. code-block:: python

    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    import numpy as np
    import xgboost as xgb
    from xgboost import collective
    from xgboost.tracker import RabitTracker


    def train_worker(task, args):
        with collective.CommunicatorContext(**args, dmlc_task_id=str(task), dmlc_timeout=60):
            rows = 10 + task
            count = collective.allreduce(np.array([rows], dtype=np.int64), collective.Op.SUM)
            assert count.item() == 21

            rng = np.random.default_rng(task)
            features = rng.normal(size=(rows, 3))
            local = xgb.DMatrix(features, label=features[:, 0], nthread=1)
            params = {"tree_method": "hist", "objective": "reg:squarederror", "nthread": 1}
            model = xgb.train(params, local, num_boost_round=3)
            if collective.get_rank() == 0:
                model.save_model("model.ubj")
            return collective.get_rank(), count.item()


    if __name__ == "__main__":
        tracker = RabitTracker(n_workers=2, host_ip="127.0.0.1", timeout=60)
        tracker.start()
        args = tracker.worker_args()
        with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
            jobs = [pool.submit(train_worker, task, args) for task in range(2)]
            print(sorted(job.result() for job in jobs))  # [(0, 21), (1, 21)]
        tracker.wait_for()


Adapting the example to a cluster
---------------------------------

* Start one tracker on a host reachable from every worker. Replace the loopback
  address with that host's address. Allow worker-to-worker connections as well
  as connections to the tracker.
* Pass the same tracker arguments and a unique task ID to each worker. Reserve
  enough slots to launch all workers concurrently. Waiting for the first task
  to finish before submitting the second leaves the first waiting for its peer.
* Give each worker its own row partition with the same feature layout. Call
  collectives and training in the same order on every worker. For example,
  moving the all-reduce inside the rank-zero branch would leave it waiting for
  contributions from the other ranks.
* Save the model once to a location accessible after the job ends. Use the
  communicator rank to choose the writer. Task submission order need not match
  rank order.

For managed integrations, see the :doc:`dask`, :doc:`spark_estimator`, and
:doc:`kubernetes` tutorials.
