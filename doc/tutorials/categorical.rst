################
Categorical Data
################

**Contents**

.. contents::
  :backlinks: none
  :local:

Since version 1.5, XGBoost has support for categorical data.  For numerical data, the
split condition is defined as :math:`value < threshold`, while for categorical data the
split is defined depending on whether partitioning or onehot encoding is used. For
partition-based splits, the splits are specified as :math:`value \in categories`, where
``categories`` is the set of categories in one feature.  If onehot encoding (the default) is used
instead, then the split is defined as :math:`value == category`. More advanced categorical
split strategy is planned for future releases and this tutorial details how to inform
XGBoost about the data type.


************************************
Training with scikit-learn Interface
************************************

The easiest way to pass categorical data into XGBoost is using dataframe and the
``scikit-learn`` interface like :class:`XGBClassifier <xgboost.XGBClassifier>`.  For
preparing the data, users need to specify the data type of input predictor as
``category``.  For ``pandas/cudf Dataframe``, this can be achieved by

.. code:: python

  X["cat_feature"].astype("category")

for all columns that represent categorical features.  After which, users can tell XGBoost
to enable training with categorical data.  Assuming that you are using the
:class:`XGBClassifier <xgboost.XGBClassifier>` for classification problem, specify the
parameter ``enable_categorical``:

.. code:: python

  # Supported tree methods are `approx` and `hist`.
  clf = xgb.XGBClassifier(tree_method="hist", enable_categorical=True, device="cuda")
  # X is the dataframe we created in previous snippet
  clf.fit(X, y)
  # Must use JSON/UBJSON for serialization, otherwise the information is lost.
  clf.save_model("categorical-model.json")


Once training is finished, most of other features can utilize the model.  For instance one
can plot the model and calculate the global feature importance:


.. code:: python

  # Get a graph
  graph = xgb.to_graphviz(clf, num_trees=1)
  # Or get a matplotlib axis
  ax = xgb.plot_tree(clf, num_trees=1)
  # Get feature importances
  clf.feature_importances_


The ``scikit-learn`` interface from dask is similar to single node version.  The basic
idea is create dataframe with category feature type, and tell XGBoost to use it by setting
the ``enable_categorical`` parameter.  See :ref:`sphx_glr_python_examples_categorical.py`
for a worked example of using categorical data with ``scikit-learn`` interface with
one-hot encoding.  A comparison between using one-hot encoded data and XGBoost's
categorical data support can be found :ref:`sphx_glr_python_examples_cat_in_the_dat.py`.

.. versionadded:: 3.0

   Support for the R package using ``factor``.

********************
Optimal Partitioning
********************

.. versionadded:: 1.6

Optimal partitioning is a technique for partitioning the categorical predictors for each
node split, the proof of optimality for numerical output was first introduced by `[1]
<#references>`__. The algorithm is used in decision trees `[2] <#references>`__, later
LightGBM `[3] <#references>`__ brought it to the context of gradient boosting trees and
now is also adopted in XGBoost as an optional feature for handling categorical
splits. More specifically, the proof by Fisher `[1] <#references>`__ states that, when
trying to partition a set of discrete values into groups based on the distances between a
measure of these values, one only needs to look at sorted partitions instead of
enumerating all possible permutations. In the context of decision trees, the discrete
values are categories, and the measure is the output leaf value.  Intuitively, we want to
group the categories that output similar leaf values. During split finding, we first sort
the gradient histogram to prepare the contiguous partitions then enumerate the splits
according to these sorted values. One of the related parameters for XGBoost is
``max_cat_to_onehot``, which controls whether one-hot encoding or partitioning should be
used for each feature. Set ``max_cat_to_onehot=1`` to use partitioning for all categorical
features. See :ref:`cat-param` for details.

===========
Vector Leaf
===========

.. versionadded:: 3.4.0

For scalar leaves, the optimal partitioning method described above avoids enumerating all
:math:`2^{k-1} - 1` binary partitions of :math:`k` categories.

For vector leaves, each category has a weight vector and there is no canonical ordering of
vectors. XGBoost induces an ordering by projecting each category weight onto the parent's
Newton update direction:

.. math::

  u_p &= \frac{w_p}{\lVert w_p \rVert_2} \\
  s_c &= u_p^T w_c

where :math:`w_p` is the parent leaf weight and :math:`w_c` is the category-level leaf
weight. The score measures how strongly category :math:`c` follows the parent update
direction.

The projection has some nice consistency properties. For one output, it agrees with the
standard scalar ordering up to reversal. For parent-aligned vector effects,

.. math::

   w_c = \alpha_c w_p

we have :math:`s_c = \alpha_c \lVert w_p \rVert_2`, so ordering the projected scores is
equivalent to ordering the scalar coefficients :math:`\alpha_c`. In general, however, it
is an approximation: category contrasts orthogonal to the parent update can be missed,
and a weak parent update provides little ordering signal.


**********************
Using native interface
**********************

The ``scikit-learn`` interface is user friendly, but lacks some features that are only
available in native interface.  For instance users cannot compute SHAP value directly.
Also native interface supports more data types. To use the native interface with
categorical data, we need to pass the similar parameter to :class:`~xgboost.DMatrix` or
:py:class:`~xgboost.QuantileDMatrix` and the :func:`train <xgboost.train>` function.  For
dataframe input:

.. code:: python

  # X is a dataframe we created in previous snippet
  Xy = xgb.DMatrix(X, y, enable_categorical=True)
  booster = xgb.train({"tree_method": "hist"}, Xy)
  # Must use JSON for serialization, otherwise the information is lost
  booster.save_model("categorical-model.json")

SHAP value computation:

.. code:: python

  SHAP = booster.predict(Xy, pred_interactions=True)

  # categorical features are listed as "c"
  print(booster.feature_types)

For other types of input, like ``numpy array``, we can tell XGBoost about the feature
types by using the ``feature_types`` parameter in :class:`DMatrix <xgboost.DMatrix>`:

.. code:: python

  # "q" is numerical feature, while "c" is categorical feature
  ft = ["q", "c", "c"]
  X: np.ndarray = load_my_data()
  assert X.shape[1] == 3
  Xy = xgb.DMatrix(X, y, feature_types=ft, enable_categorical=True)

For numerical data, the feature type can be ``"q"`` or ``"float"``, while for categorical
feature it's specified as ``"c"``.  The Dask module in XGBoost has the same interface so
:class:`dask.Array <dask.Array>` can also be used for categorical data. Lastly, the
sklearn interface :py:class:`~xgboost.XGBRegressor` has the same parameter.

.. _cat-recode:

********************************
Auto-recoding (Data Consistency)
********************************

.. versionchanged:: 3.1

  Starting with XGBoost 3.1, the **Python** interface can perform automatic re-coding for
  new inputs.

.. versionchanged:: 3.6

  The **R** interface saves factor levels and supports recoding for prediction and
  training continuation.

XGBoost identifies categorical features from dataframe column types or the
``feature_types`` parameter. For manually encoded features, XGBoost only sees the codes.
For instance, a preprocessing pipeline might map music genres to integers:

.. code-block:: python

  {"acoustic": 0, "indie": 1, "blues": 2, "country": 3}

If you supply these integer codes directly, use the same mapping during training and
prediction.

Starting with 3.1, the **Python** interface can remember the encoding and perform recoding
during inference and training continuation when the input is a dataframe (`pandas`,
`cuDF`, `polars`, `pyarrow`, `modin`). The feature support focuses on basic usage. It has
some restrictions on the types of inputs that can be accepted. First, category names must
have one of the following types:

- string
- integer, from 8-bit to 64-bit, both signed and unsigned are supported.

Other category types are not supported. Second, the input types must be strictly
consistent. For example, XGBoost will raise an error if the categorical columns in the
training set are unsigned integers whereas the test dataset has signed integer columns. If
you have categories that are not one of the supported types, you need to perform the
re-coding using a pre-processing data transformer like the
:py:class:`sklearn.preprocessing.OrdinalEncoder`. See
:ref:`sphx_glr_python_examples_cat_pipeline.py` for a worked example using an ordinal
encoder. To clarify, the type here refers to the type of the name of categories (called
``Index`` in pandas):

.. code-block:: python

  # string type
  {"acoustic": 0, "indie": 1, "blues": 2, "country": 3}
  # integer type
  {-1: 0, 1: 1, 3: 2, 7: 3}
  # depending on the dataframe implementation, it can be signed or unsigned.
  {5: 0, 1: 1, 3: 2, 7: 3}

In **R**, use factors in a data frame to let XGBoost save the levels in the model.
XGBoost matches factor levels by name, so the test data can omit or reorder levels.  A new
level raises an error. Only missing observations (``NA``) are missing in a factor, even
when a code equals the ``missing`` parameter. For older R models without saved levels,
keep the original levels in the same order.

Internally, XGBoost attempts to extract the categories from the dataframe inputs. For
inference (predict), the re-coding happens on the fly and there's no data copy (baring
some internal transformations performed by the dataframe itself). For training
continuation however, re-coding requires some extra steps if you are using the native
interface. The sklearn interface and the Dask interface can handle training continuation
automatically. Last, please note that using the re-coder with the native interface is
still experimental. It's ready for testing, but we want to observe the feature usage for a
period of time and might make some breaking changes if needed.

==========
Prediction
==========

When the new data omits ``"b"``, ``"c"`` moves from the third category to the second.
XGBoost matches ``"c"`` to its original code automatically.

.. tabs::

    .. code-tab:: python

        import pandas as pd
        import xgboost as xgb

        X = pd.DataFrame({"f": pd.Categorical(["a", "b", "c"])})
        dtrain = xgb.QuantileDMatrix(X, label=[0, 0, 1], enable_categorical=True)
        booster = xgb.train({}, dtrain, num_boost_round=2)

        X_new = pd.DataFrame({"f": pd.Categorical(["a", "c"])})
        booster.inplace_predict(X_new)

    .. code-tab:: r R

        library(xgboost)

        X <- data.frame(f = factor(c("a", "b", "c")))
        dtrain <- xgb.QuantileDMatrix(X, label = c(0, 0, 1))
        booster <- xgb.train(data = dtrain, nrounds = 2)

        X_new <- data.frame(f = factor(c("a", "c")))
        predict(booster, X_new)

===================
Continuing training
===================

To continue training with the native interface, pass the original encoding through
``feature_types`` when constructing the new DMatrix. This keeps category codes consistent
across trees. For a ``QuantileDMatrix``, use ``ref`` to reuse the training quantile cuts.

.. tabs::

    .. code-tab:: python

        dnew = xgb.QuantileDMatrix(
            X_new,
            label=[0, 1],
            feature_types=booster.get_categories(),
            enable_categorical=True,
            ref=dtrain,
        )
        booster = xgb.train({}, dnew, num_boost_round=2, xgb_model=booster)

    .. code-tab:: r R

        dnew <- xgb.QuantileDMatrix(
          X_new,
          label = c(0, 1),
          feature_types = xgb.get.categories(booster),
          ref = dtrain
        )
        booster <- xgb.train(data = dnew, nrounds = 2, xgb_model = booster)

You can also reuse the training DMatrix's encoding with
``feature_types=dtrain.get_categories()`` in Python or
``feature_types = xgb.get.categories(dtrain)`` in R.

No extra step is required for using the scikit-learn interface as long as the inputs are
dataframes. During training continuation, XGBoost will either extract the categories from
the previous model or use the categories from the new training dataset if the input model
doesn't have the information. As a side note, users can inspect the content of the
categories by exporting it to arrow arrays. This interface is still experimental:

.. code-block:: python

  categories = booster.get_categories(export_to_arrow=True)
  print(categories.to_arrow())


In addition to the notes above, there's a `blog post
<https://developer.nvidia.com/blog/training-xgboost-models-with-gpu-accelerated-polars-dataframes/>`__
about using XGBoost with Polars for categorical features with various examples.

=================
Unseen categories
=================

The re-coder handles missing categories at inference time. However, if there's a new
category during inference that's unseen during training (missing during training), a
re-coder doesn't help as it doesn't know what would be a valid code. There are various
heuristics for handling unseen categories during inference. The best and simplest approach
is to re-train the model since a new category represents a new type of data. The type of a
categorical feature is defined by the set of discrete values. If the set is changed, then
the type is considered to be different. In addition, one might add an "unknown" category
during training and synthesize some samples with this category as missing values. Lastly,
you might consider the new category similar to an existing one based on your domain
knowledge, and map to that category during ETL.


*************
Miscellaneous
*************

By default, XGBoost assumes input category codes are integers starting from 0 till the
number of categories :math:`[0, n\_categories)`. However, user might provide inputs with
invalid values due to mistakes or missing values in training dataset. It can be negative
value, integer values that can not be accurately represented by 32-bit floating point, or
values that are larger than actual number of unique categories.  During training this is
validated but for prediction it's treated as the same as not-chosen category for
performance reasons.


**********
References
**********

[1] Walter D. Fisher. "`On Grouping for Maximum Homogeneity`_". Journal of the American Statistical Association. Vol. 53, No. 284 (Dec., 1958), pp. 789-798.

[2] Trevor Hastie, Robert Tibshirani, Jerome Friedman. "`The Elements of Statistical Learning`_". Springer Series in Statistics Springer New York Inc. (2001).

[3] Guolin Ke, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye, Tie-Yan Liu. "`LightGBM\: A Highly Efficient Gradient Boosting Decision Tree`_." Advances in Neural Information Processing Systems 30 (NIPS 2017), pp. 3149-3157.


.. _On Grouping for Maximum Homogeneity: https://www.tandfonline.com/doi/abs/10.1080/01621459.1958.10501479

.. _The Elements of Statistical Learning: https://link.springer.com/book/10.1007/978-0-387-84858-7

.. _LightGBM\: A Highly Efficient Gradient Boosting Decision Tree: https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree.pdf
