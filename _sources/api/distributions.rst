Distributions
=============

.. contents:: Modules
   :local:
   :depth: 1

Variance Gamma, Normal-Inverse Gamma, Normal-Inverse Gaussian and
Generalized Hyperbolic each provide four classes in one module. These are the
joint :math:`(X,Y)` law, the marginal-of-:math:`X` law, a scalar
(:math:`d=1`) convenience wrapper, and the factor-analysis variant.
Student-t provides the joint and full-covariance marginal laws.

Univariate Distributions
-------------------------

Gamma
^^^^^

.. automodule:: normix.distributions.gamma
   :members:
   :undoc-members:
   :show-inheritance:

Inverse Gamma
^^^^^^^^^^^^^

.. automodule:: normix.distributions.inverse_gamma
   :members:
   :undoc-members:
   :show-inheritance:

Inverse Gaussian
^^^^^^^^^^^^^^^^

.. automodule:: normix.distributions.inverse_gaussian
   :members:
   :undoc-members:
   :show-inheritance:

Generalized Inverse Gaussian
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: normix.distributions.generalized_inverse_gaussian
   :members:
   :undoc-members:
   :show-inheritance:


Multivariate Distributions
---------------------------

.. automodule:: normix.distributions.normal
   :members:
   :undoc-members:
   :show-inheritance:


Mixture Distributions
----------------------

Variance Gamma
^^^^^^^^^^^^^^

.. automodule:: normix.distributions.variance_gamma
   :members:
   :undoc-members:
   :show-inheritance:

Normal Inverse Gamma
^^^^^^^^^^^^^^^^^^^^

.. automodule:: normix.distributions.normal_inverse_gamma
   :members:
   :undoc-members:
   :show-inheritance:

Student-t
^^^^^^^^^

.. automodule:: normix.distributions.student_t
   :members:
   :inherited-members: ExponentialFamily, MarginalMixture
   :exclude-members: e_step, m_step, m_step_normal, m_step_subordinator, em_convergence_params
   :show-inheritance:

Normal Inverse Gaussian
^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: normix.distributions.normal_inverse_gaussian
   :members:
   :undoc-members:
   :show-inheritance:

Generalized Hyperbolic
^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: normix.distributions.generalized_hyperbolic
   :members:
   :undoc-members:
   :show-inheritance:
