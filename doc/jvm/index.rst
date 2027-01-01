###################
XGBoost JVM Package
###################

.. raw:: html

  <a href="https://travis-ci.org/dmlc/xgboost">
  <img alt="Build Status" src="https://travis-ci.org/dmlc/xgboost.svg?branch=master">
  </a>
  <a href="https://github.com/dmlc/xgboost/blob/master/LICENSE">
  <img alt="GitHub license" src="https://dmlc.github.io/img/apache2.svg">
  </a>

You have found the XGBoost JVM Package!

.. _install_jvm_packages:

************
Installation
************

.. contents::
  :local:
  :backlinks: none

Checkout the :doc:`Installation Guide </install>` for how to install the jvm package, or
:doc:`Building from Source </build>` on how to build it from the sources.

XGBoost4J extracts its bundled native library into the JVM temporary directory by default.
To use a different directory, set the system property when starting Java, for example
``java -Dxgboostruntime.tmpdir=/var/tmp/xgboost -jar app.jar``. The directory must already
exist, be writable, and allow native libraries to be loaded. This leaves ``java.io.tmpdir``
unchanged for applications sharing the JVM. You can also use ``xgboostruntime.native.xgboost4j``
to select the library resource inside the JAR.

********
Contents
********

.. toctree::
  :maxdepth: 2

  java_intro
  XGBoost4J-Spark Tutorial <xgboost4j_spark_tutorial>
  XGBoost4J-Spark-GPU Tutorial <xgboost4j_spark_gpu_tutorial>
  Code Examples <https://github.com/dmlc/xgboost/tree/master/jvm-packages/xgboost4j-example>
  API docs <api>
  How to migrate to XGBoost-Spark jvm 3.x <xgboost_spark_migration>

.. note::

  Please note that the flink interface is still under construction.
