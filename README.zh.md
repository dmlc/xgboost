<div align="right">
  <a href="README.md">English</a> · <b>简体中文</b>
</div>

<img src="https://xgboost.ai/images/logo/xgboost-logo-trimmed.png" width=200/> eXtreme Gradient Boosting
===========

[![XGBoost-CI](https://github.com/dmlc/xgboost/workflows/XGBoost%20CI/badge.svg?branch=master)](https://github.com/dmlc/xgboost/actions)
[![Documentation Status](https://readthedocs.org/projects/xgboost/badge/?version=latest)](https://xgboost.readthedocs.io)
[![GitHub license](https://dmlc.github.io/img/apache2.svg)](./LICENSE)
[![CRAN Status Badge](https://www.r-pkg.org/badges/version/xgboost)](https://cran.r-project.org/web/packages/xgboost)
[![PyPI version](https://badge.fury.io/py/xgboost.svg)](https://pypi.python.org/pypi/xgboost/)
[![Conda version](https://img.shields.io/conda/vn/conda-forge/py-xgboost.svg)](https://anaconda.org/conda-forge/py-xgboost)
[![Optuna](https://img.shields.io/badge/Optuna-integrated-blue)](https://optuna.org)
[![Twitter](https://img.shields.io/badge/@XGBoostProject--_.svg?style=social&logo=twitter)](https://twitter.com/XGBoostProject)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/dmlc/xgboost/badge)](https://api.securityscorecards.dev/projects/github.com/dmlc/xgboost)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/comet-ml/comet-examples/blob/master/integrations/model-training/xgboost/notebooks/how_to_use_comet_with_xgboost_tutorial.ipynb)

[官方博客](https://xgboost.ai/blog) |
[官方文档](https://xgboost.readthedocs.io) |
[示例资源](demo/README.md) |
[贡献者名单](CONTRIBUTORS.md) |
[发布说明](https://xgboost.readthedocs.io/en/latest/changes/index.html)

XGBoost 是一个经过优化的分布式梯度提升库，旨在实现高度的***高效性***、***灵活性***与***可移植性***。
它在[梯度提升（Gradient Boosting）](https://en.wikipedia.org/wiki/Gradient_boosting)框架下实现了机器学习算法。
XGBoost 提供了并行的树提升（也称为 GBDT、GBM）方法，能够以快速且准确的方式解决众多数据科学问题。
同一套代码可运行在主流分布式环境中（Kubernetes、Hadoop、SGE、Dask、Spark、PySpark），并能够解决超过数十亿样本规模的问题。

许可证
-------
© Contributors, 2021. 基于 [Apache-2](https://github.com/dmlc/xgboost/blob/master/LICENSE) 许可证授权。

参与贡献
---------------------
XGBoost 由一群活跃的社区成员共同开发与使用。您的参与对于帮助项目不断完善至关重要。
请参阅[贡献者文档](https://xgboost.readthedocs.io/en/latest/contrib/index.html)。

参考文献
---------
- Tianqi Chen and Carlos Guestrin. [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754). In 22nd SIGKDD Conference on Knowledge Discovery and Data Mining, 2016
- XGBoost 起源于华盛顿大学（University of Washington）的一个研究项目。

赞助商
--------
成为赞助商并在本页面展示您的徽标。详情请参阅[赞助 XGBoost 项目](https://xgboost.ai/sponsors)。所筹资金用于支付持续集成与测试基础设施（https://xgboost-ci.net）的运营成本。

## Open Source Collective 赞助方
[![Backers on Open Collective](https://opencollective.com/xgboost/backers/badge.svg)](#backers) [![Sponsors on Open Collective](https://opencollective.com/xgboost/sponsors/badge.svg)](#sponsors)

<a id="sponsors"></a>
### 赞助商
[[成为赞助商](https://opencollective.com/xgboost#sponsor)]

<a href="https://www.nvidia.com/en-us/" target="_blank"><img src="https://raw.githubusercontent.com/xgboost-ai/xgboost-ai.github.io/master/images/sponsors/nvidia.jpg" alt="NVIDIA" width="72" height="72"></a>
<a href="https://www.comet.com/site/?utm_source=xgboost&utm_medium=github&utm_content=readme" target="_blank"><img src="https://cdn.comet.ml/img/notebook_logo.png" height="72"></a>
<a href="https://opencollective.com/tomislav1" target="_blank"><img src="https://images.opencollective.com/tomislav1/avatar/256.png" height="72"></a>
<a href="https://databento.com/?utm_source=xgboost&utm_medium=sponsor&utm_content=display"><img src="https://raw.githubusercontent.com/xgboost-ai/xgboost-ai.github.io/refs/heads/master/images/sponsors/databento.png" height="72"></a>
<a href="https://www.intel.com/" target="_blank"><img src="https://images.opencollective.com/intel-corporation/2fa85c1/logo/256.png" width="72" height="72"></a>

<a id="backers"></a>
### 支持者
[[成为支持者](https://opencollective.com/xgboost#backer)]

<a href="https://opencollective.com/xgboost#backers" target="_blank"><img src="https://opencollective.com/xgboost/backers.svg?width=890"></a>

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月22日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
