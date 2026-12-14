##########################
Frequently Asked Questions
##########################

This document contains frequently asked questions about XGBoost.

**********************
How to tune parameters
**********************
See :doc:`Parameter Tuning Guide </tutorials/param_tuning>`.

************************
Description of the model
************************
See :doc:`Introduction to Boosted Trees </tutorials/model>`.

********************
I have a big dataset
********************
XGBoost is designed to be memory efficient. Usually it can handle problems as long as the data fits into your memory.
This usually means millions of instances.

If you are running out of memory, checkout the tutorial page for using :doc:`distributed training </tutorials/index>` with one of the many frameworks, or the :doc:`external memory version </tutorials/external_memory>` for using external memory.


**********************************
How to handle categorical feature?
**********************************
Visit :doc:`this tutorial </tutorials/categorical>` for a walkthrough of categorical data handling and some worked examples.

******************************************************************
Why not implement distributed XGBoost on top of X (Spark, Hadoop)?
******************************************************************
The first fact we need to know is going distributed does not necessarily solve all the problems.
Instead, it creates more problems such as more communication overhead and fault tolerance.
The ultimate question will still come back to how to push the limit of each computation node
and use less resources to complete the task (thus with less communication and chance of failure).

To achieve these, we decide to reuse the optimizations in the single node XGBoost and build the distributed version on top of it.
The demand for communication in machine learning is rather simple, in the sense that we can depend on a limited set of APIs.
Such design allows us to reuse most of the code, while being portable to major platforms such as Hadoop/Yarn, MPI, SGE.
Most importantly, it pushes the limit of the computation resources we can use.

****************************************
How can I port a model to my own system?
****************************************
The model and data format of XGBoost are exchangeable,
which means the model trained by one language can be loaded in another.
This means you can train the model using R, while running prediction using
Java or C++, which are more common in production systems.
You can also train the model using distributed versions,
and load them in from Python to do some interactive analysis. See :doc:`Model IO </tutorials/saving_model>` for more information.

**************************
Do you support LambdaMART?
**************************
Yes, XGBoost implements LambdaMART. Checkout the objective section in :doc:`parameters </parameter>`.

*******************************
How to deal with missing values
*******************************
XGBoost supports missing values by default.
In tree algorithms, branch directions for missing values are learned during training.
Note that the gblinear booster treats missing values as zeros.

When the ``missing`` parameter is specified, values in the input predictor that is equal to
``missing`` will be treated as missing and removed.  By default it's set to ``NaN``.

**************************************
Slightly different result between runs
**************************************
This could happen, due to non-determinism in floating point summation order and multi-threading. Also, data partitioning changes by distributed framework can be an issue as well. Though the general accuracy will usually remain the same.

**********************************************************
Why do I see different results with sparse and dense data?
**********************************************************

The tree booster treats entries that are not stored in a sparse matrix as
missing values. A stored zero is a valid feature value when zero is not the
configured missing value. For example, removing explicit zeros from a SciPy
sparse matrix can change how a tree routes those rows. Converting that matrix
to a dense array instead fills the omitted entries with zeros, which can also
change the result. The linear booster treats omitted entries as zeros.

When a tree separates missing values from observed values, a model dump can
show a split threshold outside the range of the observed values. Such a
threshold lets all observed values go to one child while the missing values
follow the other child. It does not mean that an out-of-range value was present
in the training data.
