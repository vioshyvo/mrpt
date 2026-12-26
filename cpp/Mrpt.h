#ifndef CPP_MRPT_H_
#define CPP_MRPT_H_

#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "miniselect/pdqselect.h"

struct Mrpt_Parameters {
  int n_trees = 0;               /**< Number of trees in the index. */
  int depth = 0;                 /**< Depth of the trees in the index. */
  int k = 0;                     /**< Number of nearest neighbors searched for (if the index is
                                    autotuned; otherwise 0). */
  int votes = 0;                 /**< Optimal vote threshold (if the index is autotuned and the
                                    target recall is set; otherwise 0). */
  double estimated_qtime = 0.0;  /**< Estimated query time (if the index is autotuned and the target
                                    recall is set; otherwise 0.0). */
  double estimated_recall = 0.0; /**< Estimated recall (if the index is autotuned and the target
                                    recall is set; otherwise 0.0). */
};

class Mrpt {
 public:
  /** @name Constructors
   * The constructor does not actually build the index. The building is done
   * by the function grow() which has to be called before queries can be made.
   * There are two different versions of the constructor which differ only
   * by the type of the input data. The first version takes the data set
   * as `Ref` to `MatrixXf`, which means that the argument
   * can be either `MatrixXf` or `Map<MatrixXf>` (also certain blocks of
   * `MatrixXf` may be accepted, see
   * [Eigen::Ref](https://eigen.tuxfamily.org/dox/TopicFunctionTakingEigenTypes.html)
   * for more information). The second version takes a float
   * pointer to an array containing the data set, and the dimension and
   * the sample size of the data. There are also corresponding versions
   * of all the member functions which take input data. In all cases the data
   * is assumed to be stored in column-major order such that each data point
   * is stored contiguously in memory. In all cases no copies are made of
   * the original data matrix. */

  /**
   * @param X_ Eigen ref to the data set, stored as one data point per column
   */
  Mrpt(const Eigen::Ref<const Eigen::MatrixXf> &X_)
      : X(Eigen::Map<const Eigen::MatrixXf>(X_.data(), X_.rows(), X_.cols())),
        n_samples(X_.cols()),
        dim(X_.rows()) {}

  /**
   * @param X_ a float array containing the data set with each data point
   * stored contiguously in memory
   * @param dim_ dimension of the data
   * @param n_samples_ number of data points
   */
  Mrpt(const float *X_, int dim_, int n_samples_)
      : X(Eigen::Map<const Eigen::MatrixXf>(X_, dim_, n_samples_)),
        n_samples(n_samples_),
        dim(dim_) {}

  /**@}*/

  /** @name Normal index building.
   * Build a normal (not autotuned) index.
   */

  /**
   * Build a normal index.
   *
   * @param n_trees_ number of trees to be grown
   * @param depth_ depth of the trees; in the set
   * \f$\{1,2, \dots ,\lfloor \log_2 (n) \rfloor \}\f$, where \f$n \f$ is the
   * number of data points
   * @param density_ expected proportion of non-zero components in the
   * random vectors; on the interval \f$(0,1]\f$; default value sets density to
   * \f$ 1 / \sqrt{d} \f$, where \f$d\f$ is the dimension of the data
   * @param seed seed given to a rng when generating random vectors;
   * a default value 0 initializes the rng randomly with std::random_device
   */
  void grow(int n_trees_, int depth_, float density_ = -1.0, int seed = 0) {
    if (!empty()) {
      throw std::logic_error("The index has already been grown.");
    }

    if (n_trees_ <= 0) {
      throw std::out_of_range("The number of trees must be positive.");
    }

    if (depth_ <= 0 || depth_ > std::log2(n_samples)) {
      throw std::out_of_range("The depth must belong to the set {1, ... , log2(n)}.");
    }

    if (density_ < -1.0001 || density_ > 1.0001 || (density_ > -0.9999 && density_ < -0.0001)) {
      throw std::out_of_range("The density must be on the interval (0,1].");
    }

    n_trees = n_trees_;
    depth = depth_;
    n_pool = n_trees_ * depth_;
    n_array = count_internal_nodes(depth_);

    if (density_ < 0) {
      density = 1.0 / std::sqrt(dim);
    } else {
      density = density_;
    }

    density < 1 ? build_sparse_random_matrix(sparse_random_matrix, n_pool, dim, density, seed)
                : build_dense_random_matrix(dense_random_matrix, n_pool, dim, seed);

    split_points = Eigen::MatrixXf(n_array, n_trees);
    tree_leaves = std::vector<std::vector<int>>(n_trees);

    count_first_leaf_indices_all(leaf_first_indices_all, n_samples, depth);
    leaf_first_indices = leaf_first_indices_all[depth];

#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int n_tree = 0; n_tree < n_trees; ++n_tree) {
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> tree_projections;

      if (density < 1) {
        tree_projections.resize(depth, n_samples);
        const int *outer = sparse_random_matrix.outerIndexPtr();
        const int *inner = sparse_random_matrix.innerIndexPtr();
        const float *values = sparse_random_matrix.valuePtr();
        const int first_row = n_tree * depth;

        for (int sample = 0; sample < n_samples; ++sample) {
          for (int d = 0; d < depth; ++d) {
            float projection = 0.0f;
            const int row = first_row + d;
            for (int p = outer[row]; p < outer[row + 1]; ++p)
              projection += values[p] * X(inner[p], sample);
            tree_projections(d, sample) = projection;
          }
        }
      } else {
        tree_projections.noalias() = dense_random_matrix.middleRows(n_tree * depth, depth) * X;
      }

      tree_leaves[n_tree] = std::vector<int>(n_samples);
      std::vector<int> &indices = tree_leaves[n_tree];
      std::iota(indices.begin(), indices.end(), 0);

      grow_tree(indices, n_tree, tree_projections);
    }
  }

  /**@}*/

  /** @name Autotuned index building
   * Builds an index by autotuning such that the parameters giving the fastest
   * query time at the target recall level are found. If the target recall level
   * is not reached at all, then an index giving the highest recall level
   * is built. The parameters() function can be used to retrieve these optimal
   * parameter values and the estimated query time and the estimated recall.
   * There is a version which uses a separate set of test queries (`grow`),
   * and a version which samples a test set from the data set (`grow_autotune`).
   */

  /**
   * Build an autotuned index.
   *
   * @param target_recall target recall level; on the range [0,1]
   * @param Q Eigen ref to the the test queries (col = data point, row =
   * dimension).
   * @param k_ number of nearest neighbors searched for
   * @param trees_max number of trees grown; default value -1 sets this to
   * \f$ \mathrm{min}(\sqrt{n}, 1000)\f$, where \f$n\f$ is the number of data
   * points.
   * @param depth_max maximum depth of trees considered when searching for
   * optimal parameters; in the set
   * \f$\{1,2, \dots ,\lfloor \log_2 (n) \rfloor \}\f$, where \f$n \f$
   * is the number of data points; default value -1 sets this to
   * \f$ \log_2(n) - 4 \f$, where \f$n\f$ is the number of data points
   * @param depth_min_ minimum depth of trees considered when searching for
   * optimal parameters; in the set
   * \f$\{1,2, \dots ,\lfloor \log_2 (n) \rfloor \}\f$; a default value -1
   * sets this to \f$ \mathrm{max}(\lfloor \log_2 (n) \rfloor - 11, 5)\f$
   * @param votes_max_ maximum number of votes considered when searching for
   * optimal parameters; a default value -1 sets this to
   * \f$ \mathrm{max}(\lfloor \mathrm{trees\_max} / 10 \rfloor,
   * \mathrm{min}(10, \mathrm{trees\_max})) \f$
   * @param density expected proportion of non-zero components in the random
   * vectors; default value -1.0 sets this to \f$ 1 / \sqrt{d} \f$, where \f$
   * d\f$ is the dimension of data
   * @param seed seed given to a rng when generating random vectors;
   * a default value 0 initializes the rng randomly with std::random_device
   */
  void grow(double target_recall, const Eigen::Ref<const Eigen::MatrixXf> &Q, int k_,
            int trees_max = -1, int depth_max = -1, int depth_min_ = -1, int votes_max_ = -1,
            float density = -1.0, int seed = 0) {
    if (target_recall < 0.0 - epsilon || target_recall > 1.0 + epsilon) {
      throw std::out_of_range("Target recall must be on the interval [0,1].");
    }

    grow(Q, k_, trees_max, depth_max, depth_min_, votes_max_, density, seed);
    prune(target_recall);
  }

  /** Build an autotuned index.
   *
   * @param target_recall target recall level; on the range [0,1]
   * @param Q float array containing the test queries
   * @param n_test number of test queries
   * @param k_ number of nearest neighbors searched for
   * @param trees_max number of trees grown; default value -1 sets this to
   * \f$ \mathrm{min}(\sqrt{n}, 1000)\f$, where \f$n\f$ is the number of data
   * points.
   * @param depth_max maximum depth of trees considered when searching for
   * optimal parameters; in the set
   * \f$\{1,2, \dots ,\lfloor \log_2 (n) \rfloor \}\f$, where \f$n \f$
   * is the number of data points; default value -1 sets this to
   * \f$ \log_2(n) - 4 \f$, where \f$n\f$ is the number of data points
   * @param depth_min_ minimum depth of trees considered when searching for
   * optimal parameters; in the set
   * \f$\{1,2, \dots ,\lfloor \log_2 (n) \rfloor \}\f$; a default value -1
   * sets this to \f$ \mathrm{max}(\lfloor \log_2 (n) \rfloor - 11, 5)\f$
   * @param votes_max_ maximum number of votes considered when searching for
   * optimal parameters; a default value -1 sets this to
   * \f$ \mathrm{max}(\lfloor \mathrm{trees\_max} / 10 \rfloor,
   * \mathrm{min}(10, \mathrm{trees\_max})) \f$
   * @param density expected proportion of non-zero components in the random
   * vectors; default value -1.0 sets this to \f$ 1 / \sqrt{d} \f$, where \f$
   * d\f$ is the dimension of data
   * @param seed seed given to a rng when generating random vectors;
   * a default value 0 initializes the rng randomly with std::random_device
   * @param indices_test parameter used by the version which uses no
   * separate test set, leave empty.
   */
  void grow(double target_recall, const float *Q, int n_test, int k_, int trees_max = -1,
            int depth_max = -1, int depth_min_ = -1, int votes_max_ = -1, float density = -1.0,
            int seed = 0, const std::vector<int> &indices_test = {}) {
    if (target_recall < 0.0 - epsilon || target_recall > 1.0 + epsilon) {
      throw std::out_of_range("Target recall must be on the interval [0,1].");
    }

    grow(Q, n_test, k_, trees_max, depth_max, depth_min_, votes_max_, density, seed, indices_test);
    prune(target_recall);
  }

  /** Build an autotuned index sampling test queries from the training set.
   *
   * @param target_recall target recall level; on the range [0,1]
   * @param n_test number of test queries
   * @param k_ number of nearest neighbors searched for
   * @param trees_max number of trees grown; default value -1 sets this to
   * \f$ \mathrm{min}(\sqrt{n}, 1000)\f$, where \f$n\f$ is the number of data
   * points.
   * @param depth_max maximum depth of trees considered when searching for
   * optimal parameters; in the set
   * \f$\{1,2, \dots ,\lfloor \log_2 (n) \rfloor \}\f$, where \f$n \f$
   * is the number of data points; default value -1 sets this to
   * \f$ \log_2(n) - 4 \f$, where \f$n\f$ is the number of data points
   * @param depth_min_ minimum depth of trees considered when searching for
   * optimal parameters; in the set
   * \f$\{1,2, \dots ,\lfloor \log_2 (n) \rfloor \}\f$; a default value -1
   * sets this to \f$ \mathrm{max}(\lfloor \log_2 (n) \rfloor - 11, 5)\f$
   * @param votes_max_ maximum number of votes considered when searching for
   * optimal parameters; a default value -1 sets this to
   * \f$ \mathrm{max}(\lfloor \mathrm{trees\_max} / 10 \rfloor,
   * \mathrm{min}(10, \mathrm{trees\_max})) \f$
   * @param density_ expected proportion of non-zero components in the random
   * vectors; default value -1.0 sets this to \f$ 1 / \sqrt{d} \f$, where \f$
   * d\f$ is the dimension of data
   * @param seed seed given to a rng when generating random vectors;
   * a default value 0 initializes the rng randomly with std::random_device
   * @param n_test number of test queries sampled from the training set.
   */
  void grow_autotune(double target_recall, int k_, int trees_max = -1, int depth_max = -1,
                     int depth_min_ = -1, int votes_max_ = -1, float density_ = -1.0, int seed = 0,
                     int n_test = 100) {
    if (n_test < 1) {
      throw std::out_of_range("Test set size must be > 0.");
    }

    n_test = n_test > n_samples ? n_samples : n_test;
    std::vector<int> indices_test(sample_indices(n_test, seed));
    const Eigen::MatrixXf Q(subset(indices_test));

    grow(target_recall, Q.data(), Q.cols(), k_, trees_max, depth_max, depth_min_, votes_max_,
         density_, seed, indices_test);
  }

  /**
   * Get the optimal parameters and the estimated recall and query time found
   * by autotuning. If the index is autotuned without preset recall level,
   * `estimated_recall`, `estimated_qtime` and `votes` are set to their
   * default value 0, and `n_trees` and `depth` are set to `trees_max` and
   * `depth_max, respectively. If the index is not autotuned,
   * `estimated_recall`, `estimated_qtime`, `votes` and `k` are all set to
   * their default value 0.
   *
   * @return parameters of the index
   */
  Mrpt_Parameters parameters() const {
    if (index_type == normal || index_type == autotuned_unpruned) {
      Mrpt_Parameters p;
      p.n_trees = n_trees;
      p.depth = depth;
      p.k = par.k;
      return p;
    }

    return par;
  }

  /**
   * Get whether the index has been autotuned.
   *
   * @return true if the index has been autotuned, false otherwise.
   */
  bool is_autotuned() const { return index_type == autotuned; }

  /**@}*/

  /** @name Autotuned index building without preset recall level
   * Build an autotuned index. This version does not require prespecifying
   * a target recall level, but an index generated by this function can be used
   * to subset different indices with different recall levels. This is done by
   * subset(). The function optimal_parameters() can be used to retrieve a
   * pareto frontier of optimal parameters. There is a version which uses a
   * separate set of test queries (`grow`), and a version which samples a
   * test set from the data set (`grow_autotune`).
   */

  /**@{*/

  /** Build an autotuned index without prespecifying a recall level.
   *
   * @param data a float array containing the test queries.
   * @param n_test number of test queries
   * @param k_ number of nearest neighbors searched for
   * @param trees_max number of trees grown; default value -1 sets this to
   * \f$ \mathrm{min}(\sqrt{n}, 1000)\f$, where \f$n\f$ is the number of data
   *points.
   * @param depth_max maximum depth of trees considered when searching for
   * optimal parameters; in the set
   * \f$\{1,2, \dots ,\lfloor \log_2 (n) \rfloor \}\f$, where \f$n \f$
   * is the number of data points; default value -1 sets this to
   * \f$ \log_2(n) - 4 \f$, where \f$n\f$ is the number of data points
   * @param depth_min_ minimum depth of trees considered when searching for
   * optimal parameters; in the set
   * \f$\{1,2, \dots ,\lfloor \log_2 (n) \rfloor \}\f$; a default value -1
   * sets this to \f$ \mathrm{max}(\lfloor \log_2 (n) \rfloor - 11, 5)\f$
   * @param votes_max_ maximum number of votes considered when searching for
   * optimal parameters; a default value -1 sets this to
   * \f$ \mathrm{max}(\lfloor \mathrm{trees\_max} / 10 \rfloor,
   * \mathrm{min}(10, \mathrm{trees\_max})) \f$
   * @param density_ expected proportion of non-zero components in the random
   *vectors; default value -1.0 sets this to \f$ 1 / \sqrt{d} \f$, where \f$
   *d\f$ is the dimension of data
   * @param seed seed given to a rng when generating random vectors;
   * a default value 0 initializes the rng randomly with std::random_device
   * @param indices_test parameter used by the version which uses no
   * separate test set, leave empty.
   **/
  void grow(const float *data, int n_test, int k_, int trees_max = -1, int depth_max = -1,
            int depth_min_ = -1, int votes_max_ = -1, float density_ = -1.0, int seed = 0,
            const std::vector<int> &indices_test = {}) {
    if (trees_max == -1) {
      trees_max = std::min(std::sqrt(n_samples), 1000.0);
    }

    if (depth_min_ == -1) {
      depth_min_ = std::max(static_cast<int>(std::log2(n_samples) - 11), 5);
    }

    if (depth_max == -1) {
      depth_max = std::max(static_cast<int>(std::log2(n_samples) - 4), depth_min_);
    }

    if (votes_max_ == -1) {
      votes_max_ = std::max(trees_max / 10, std::min(trees_max, 10));
    }

    if (density_ > -1.0001 && density_ < -0.9999) {
      density_ = 1.0 / std::sqrt(dim);
    }

    if (!empty()) {
      throw std::logic_error("The index has already been grown.");
    }

    if (k_ <= 0 || k_ > n_samples) {
      throw std::out_of_range("k_ must belong to the set {1, ..., n}.");
    }

    if (trees_max <= 0) {
      throw std::out_of_range("trees_max must be positive.");
    }

    if (depth_max <= 0 || depth_max > std::log2(n_samples)) {
      throw std::out_of_range("depth_max must belong to the set {1, ... , log2(n)}.");
    }

    if (depth_min_ <= 0 || depth_min_ > depth_max) {
      throw std::out_of_range("depth_min_ must belong to the set {1, ... , depth_max}");
    }

    if (votes_max_ <= 0 || votes_max_ > trees_max) {
      throw std::out_of_range("votes_max_ must belong to the set {1, ... , trees_max}.");
    }

    if (density_ < 0.0 || density_ > 1.0001) {
      throw std::out_of_range("The density must be on the interval (0,1].");
    }

    if (n_samples < 101) {
      throw std::out_of_range("Sample size must be at least 101 to autotune an index.");
    }

    depth_min = depth_min_;
    votes_max = votes_max_;
    k = k_;

    const Eigen::Map<const Eigen::MatrixXf> Q(data, dim, n_test);

    grow(trees_max, depth_max, density_, seed);
    Eigen::MatrixXi exact(k, n_test);
    compute_exact(Q, exact, indices_test);

    std::vector<Eigen::MatrixXd> recalls(depth_max - depth_min + 1);
    cs_sizes = std::vector<Eigen::MatrixXd>(depth_max - depth_min + 1);

    for (int d = depth_min; d <= depth_max; ++d) {
      recalls[d - depth_min] = Eigen::MatrixXd::Zero(votes_max, trees_max);
      cs_sizes[d - depth_min] = Eigen::MatrixXd::Zero(votes_max, trees_max);
    }

    for (int i = 0; i < n_test; ++i) {
      std::vector<Eigen::MatrixXd> recall_tmp(depth_max - depth_min + 1);
      std::vector<Eigen::MatrixXd> cs_size_tmp(depth_max - depth_min + 1);

      const Eigen::Index exact_offset = static_cast<Eigen::Index>(i) * static_cast<Eigen::Index>(k);
      count_elected(Q.col(i), Eigen::Map<Eigen::VectorXi>(exact.data() + exact_offset, k),
                    votes_max, recall_tmp, cs_size_tmp);

      for (int d = depth_min; d <= depth_max; ++d) {
        recalls[d - depth_min] += recall_tmp[d - depth_min];
        cs_sizes[d - depth_min] += cs_size_tmp[d - depth_min];
      }
    }

    for (int d = depth_min; d <= depth_max; ++d) {
      recalls[d - depth_min] /= static_cast<double>(k) * static_cast<double>(n_test);
      cs_sizes[d - depth_min] /= n_test;
    }

    fit_times(Q);
    std::set<Mrpt_Parameters, decltype(is_faster) *> pars = list_parameters(recalls);
    opt_pars = pareto_frontier(pars);

    index_type = autotuned_unpruned;
    par.k = k_;
  }

  /** Build an autotuned index without prespecifying a recall level.
   *
   * @param Q Eigen ref to the test queries.
   * @param k_ number of nearest neighbors searched for
   * @param trees_max number of trees grown; default value -1 sets this to
   * \f$ \mathrm{min}(\sqrt{n}, 1000)\f$, where \f$n\f$ is the number of data
   * points.
   * @param depth_max depth of trees grown; ; on the set
   * \f$\{1,2, \dots ,\lfloor \log_2 (n) \rfloor \}\f$, where \f$n \f$
   * is the number of data points; default value -1 sets this to
   * \f$ \log_2(n) - 4 \f$, where \f$n\f$ is the number of data points
   * @param depth_min_ minimum depth of trees considered when searching for
   * optimal parameters on the set
   * \f$\{1,2, \dots ,\lfloor \log_2 (n) \rfloor \}\f$; a default value -1
   * sets this to \f$ \mathrm{max}(\lfloor \log_2 (n) \rfloor - 11, 5)\f$
   * @param votes_max_ maximum number of votes considered when searching for
   * optimal parameters; a default value -1 sets this to
   * \f$ \mathrm{max}(\lfloor \mathrm{trees\_max} / 10 \rfloor,
   * \mathrm{min}(10, \mathrm{trees\_max})) \f$
   * @param density_ expected proportion of non-zero components of random
   * vectors; default value -1.0 sets this to \f$ 1 / \sqrt{d} \f$, where \f$
   * d\f$ is the dimension of data
   * @param seed seed given to a rng when generating random vectors;
   * a default value 0 initializes the rng randomly with std::random_device
   */
  void grow(const Eigen::Ref<const Eigen::MatrixXf> &Q, int k_, int trees_max = -1,
            int depth_max = -1, int depth_min_ = -1, int votes_max_ = -1, float density_ = -1.0,
            int seed = 0) {
    if (Q.rows() != dim) {
      throw std::invalid_argument("Dimensions of the data and the validation set do not match.");
    }

    grow(Q.data(), Q.cols(), k_, trees_max, depth_max, depth_min_, votes_max_, density_, seed);
  }

  /** Build an autotuned index sampling test queries from the training set
   * and without prespecifying a recall level.
   *
   * @param k_ number of nearest neighbors searched for
   * @param trees_max number of trees grown; default value -1 sets this to
   * \f$ \mathrm{min}(\sqrt{n}, 1000)\f$, where \f$n\f$ is the number of data
   * points.
   * @param depth_max depth of trees grown; in the set
   * \f$\{1,2, \dots ,\lfloor \log_2 (n) \rfloor \}\f$, where \f$n \f$
   * is the number of data points; default value -1 sets this to
   * \f$ \log_2(n) - 4 \f$, where \f$n\f$ is the number of data points
   * @param depth_min_ minimum depth of trees considered when searching for
   * optimal parameters on the set
   * \f$\{1,2, \dots ,\lfloor \log_2 (n) \rfloor \}\f$; a default value -1
   * sets this to \f$ \mathrm{max}(\lfloor \log_2 (n) \rfloor - 11, 5)\f$
   * @param votes_max_ maximum number of votes considered when searching for
   * optimal parameters; a default value -1 sets this to
   * \f$ \mathrm{max}(\lfloor \mathrm{trees\_max} / 10 \rfloor,
   * \mathrm{min}(10, \mathrm{trees\_max})) \f$
   * @param density_ expected proportion of non-zero components of random
   * vectors; default value -1.0 sets this to \f$ 1 / \sqrt{d} \f$, where \f$
   * d\f$ is the dimension of data
   * @param seed seed given to a rng when generating random vectors;
   * a default value 0 initializes the rng randomly with std::random_device
   * @param n_test number of test queries sampled from the training set.
   */
  void grow_autotune(int k_, int trees_max = -1, int depth_max = -1, int depth_min_ = -1,
                     int votes_max_ = -1, float density_ = -1.0, int seed = 0, int n_test = 100) {
    if (n_test < 1) {
      throw std::out_of_range("Test set size must be > 0.");
    }

    n_test = n_test > n_samples ? n_samples : n_test;
    std::vector<int> indices_test(sample_indices(n_test, seed));
    const Eigen::MatrixXf Q(subset(indices_test));

    grow(Q.data(), Q.cols(), k_, trees_max, depth_max, depth_min_, votes_max_, density_, seed,
         indices_test);
  }

  /** Create a new index by copying trees from an autotuned index grown
   * without a prespecified recall level. The index is created so that
   * it gives a fastest query time at the recall level given as the parameter.
   * If this recall level is not met, then it creates an index with a
   * highest possible recall level.
   *
   * @param target_recall target recall level; on the range [0,1]
   * @return an autotuned Mrpt index with a recall level at least as high as
   * target_recall
   */
  Mrpt subset(double target_recall) const {
    if (target_recall < 0.0 - epsilon || target_recall > 1.0 + epsilon) {
      throw std::out_of_range("Target recall must be on the interval [0,1].");
    }

    Mrpt index2(X);
    index2.par = parameters(target_recall);

    int depth_max = depth;

    index2.n_trees = index2.par.n_trees;
    index2.depth = index2.par.depth;
    index2.votes = index2.par.votes;
    index2.n_pool = index2.depth * index2.n_trees;
    index2.n_array = count_internal_nodes(index2.depth);
    index2.tree_leaves.assign(tree_leaves.begin(), tree_leaves.begin() + index2.n_trees);
    index2.leaf_first_indices_all = leaf_first_indices_all;
    index2.density = density;
    index2.k = k;

    index2.split_points = split_points.topLeftCorner(index2.n_array, index2.n_trees);
    index2.leaf_first_indices = leaf_first_indices_all[index2.depth];
    if (index2.density < 1) {
      index2.sparse_random_matrix =
          Eigen::SparseMatrix<float, Eigen::RowMajor>(index2.n_pool, index2.dim);
      for (int n_tree = 0; n_tree < index2.n_trees; ++n_tree)
        index2.sparse_random_matrix.middleRows(n_tree * index2.depth, index2.depth) =
            sparse_random_matrix.middleRows(n_tree * depth_max, index2.depth);
    } else {
      index2.dense_random_matrix =
          Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>(index2.n_pool,
                                                                                index2.dim);
      for (int n_tree = 0; n_tree < index2.n_trees; ++n_tree)
        index2.dense_random_matrix.middleRows(n_tree * index2.depth, index2.depth) =
            dense_random_matrix.middleRows(n_tree * depth_max, index2.depth);
    }
    index2.index_type = autotuned;

    return index2;
  }

  /** Create a new index by copying trees from an autotuned index grown
   * without a prespecified recall level. The index is created so that
   * it gives a fastest query time at the recall level given as the parameter.
   * If this recall level is not met, then it creates an index with a
   * highest possible recall level. This function differs from subset() only
   * by the return value.
   *
   * @param target_recall target recall level; on the range [0,1]
   * @return pointer to a dynamically allocated autotuned Mrpt index with
   * a recall level at least as high as target_recall
   */
  Mrpt *subset_pointer(double target_recall) const {
    if (target_recall < 0.0 - epsilon || target_recall > 1.0 + epsilon) {
      throw std::out_of_range("Target recall must be on the interval [0,1].");
    }

    Mrpt *index2 = new Mrpt(X);
    index2->par = parameters(target_recall);

    int depth_max = depth;

    index2->n_trees = index2->par.n_trees;
    index2->depth = index2->par.depth;
    index2->votes = index2->par.votes;
    index2->n_pool = index2->depth * index2->n_trees;
    index2->n_array = count_internal_nodes(index2->depth);
    index2->tree_leaves.assign(tree_leaves.begin(), tree_leaves.begin() + index2->n_trees);
    index2->leaf_first_indices_all = leaf_first_indices_all;
    index2->density = density;
    index2->k = k;

    index2->split_points = split_points.topLeftCorner(index2->n_array, index2->n_trees);
    index2->leaf_first_indices = leaf_first_indices_all[index2->depth];
    if (index2->density < 1) {
      index2->sparse_random_matrix =
          Eigen::SparseMatrix<float, Eigen::RowMajor>(index2->n_pool, index2->dim);
      for (int n_tree = 0; n_tree < index2->n_trees; ++n_tree)
        index2->sparse_random_matrix.middleRows(n_tree * index2->depth, index2->depth) =
            sparse_random_matrix.middleRows(n_tree * depth_max, index2->depth);
    } else {
      index2->dense_random_matrix =
          Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>(index2->n_pool,
                                                                                index2->dim);
      for (int n_tree = 0; n_tree < index2->n_trees; ++n_tree)
        index2->dense_random_matrix.middleRows(n_tree * index2->depth, index2->depth) =
            dense_random_matrix.middleRows(n_tree * depth_max, index2->depth);
    }
    index2->index_type = autotuned;

    return index2;
  }

  /**
   * Return the pareto frontier of optimal parameters for an index which
   * is autotuned without setting a recall level. This means that each
   * parameter combination in a returned vector is optimal in a sense
   * that it is a fastest (measured by query time) parameter combination
   * to obtain as least as high recall level that it has.
   *
   * @return vector of optimal parameters
   */
  std::vector<Mrpt_Parameters> optimal_parameters() const {
    if (index_type == normal) {
      throw std::logic_error(
          "The list of optimal parameters cannot be "
          "retrieved for the non-autotuned index.");
    }
    if (index_type == autotuned) {
      throw std::logic_error(
          "The list of optimal parameters cannot be retrieved for the index "
          "which has already been subsetted or deleted to the target recall "
          "level.");
    }

    std::vector<Mrpt_Parameters> new_pars;
    std::copy(opt_pars.begin(), opt_pars.end(), std::back_inserter(new_pars));
    return new_pars;
  }

  /**@}*/

  /** @name Approximate k-nn search
   * A query using a non-autotuned index. Finds k approximate nearest neighbors
   * from a data set X for a query point q. Because the index is not autotuned,
   * k and vote threshold are set manually. The indices of k nearest neighbors
   * are written to a buffer out, which has to be preallocated to have at least
   * length k. Optionally also Euclidean distances to these k nearest points
   * are written to a buffer out_distances. If there are less than k points in
   * the candidate set, -1 is written to the remaining locations of the
   * output buffers.
   */

  /**
   * Approximate k-nn search using a normal index.
   *
   * @param data pointer to an array containing the query point
   * @param k number of nearest neighbors searched for
   * @param vote_threshold - number of votes required for a query point to be
   * included in the candidate set
   * @param out output buffer (size = k) for the indices of k approximate
   * nearest neighbors
   * @param out_distances optional output buffer (size = k) for distances to k
   * approximate nearest neighbors
   * @param out_n_elected optional output parameter (size = 1) for the candidate
   * set size
   */
  void query(const float *data, int k, int vote_threshold, int *out, float *out_distances = nullptr,
             int *out_n_elected = nullptr) const {
    if (k <= 0 || k > n_samples) {
      throw std::out_of_range("k must belong to the set {1, ..., n}.");
    }

    if (vote_threshold <= 0 || vote_threshold > n_trees) {
      throw std::out_of_range("vote_threshold must belong to the set {1, ... , n_trees}.");
    }

    if (empty()) {
      throw std::logic_error("The index must be built before making queries.");
    }

    const Eigen::Map<const Eigen::VectorXf> q(data, dim);

    Eigen::VectorXf projected_query(n_pool);
    if (density < 1)
      projected_query.noalias() = sparse_random_matrix * q;
    else
      projected_query.noalias() = dense_random_matrix * q;

    std::vector<int> found_leaves(n_trees);

    /*
     * The following loops over all trees, and routes the query to exactly one
     * leaf in each.
     */
    for (int n_tree = 0; n_tree < n_trees; ++n_tree) {
      int idx_tree = 0;
      for (int d = 0; d < depth; ++d) {
        const int j = n_tree * depth + d;
        const int idx_left = 2 * idx_tree + 1;
        const int idx_right = idx_left + 1;
        const float split_point = split_points(idx_tree, n_tree);
        if (projected_query(j) <= split_point) {
          idx_tree = idx_left;
        } else {
          idx_tree = idx_right;
        }
      }
      found_leaves[n_tree] = idx_tree - (1 << depth) + 1;
    }

    int n_elected = 0, max_leaf_size = n_samples / (1 << depth) + 1;
    Eigen::VectorXi elected(n_trees * max_leaf_size);
    Eigen::VectorXi votes = Eigen::VectorXi::Zero(n_samples);

    // count votes
    for (int n_tree = 0; n_tree < n_trees; ++n_tree) {
      int leaf_begin = leaf_first_indices[found_leaves[n_tree]];
      int leaf_end = leaf_first_indices[found_leaves[n_tree] + 1];
      const std::vector<int> &indices = tree_leaves[n_tree];
      for (int i = leaf_begin; i < leaf_end; ++i) {
        int idx = indices[i];
        if (++votes(idx) == vote_threshold) elected(n_elected++) = idx;
      }
    }

    if (out_n_elected) {
      *out_n_elected = n_elected;
    }

    exact_knn(q, k, elected, n_elected, out, out_distances);
  }

  /**
   *  Approximate k-nn search using a normal index.
   *
   * @param q Eigen ref to the query point
   * @param k number of nearest neighbors searched for
   * @param vote_threshold number of votes required for a query point to be
   * included in the candidate set
   * @param out output buffer (size = k) for the indices of k approximate
   * nearest neighbors
   * @param out_distances optional output buffer (size = k) for distances to k
   * approximate nearest neighbors
   * @param out_n_elected optional output parameter (size = 1) for the candidate
   * set size
   */
  void query(const Eigen::Ref<const Eigen::VectorXf> &q, int k, int vote_threshold, int *out,
             float *out_distances = nullptr, int *out_n_elected = nullptr) const {
    query(q.data(), k, vote_threshold, out, out_distances, out_n_elected);
  }

  /**@}*/

  /** @name Approximate k-nn search using autotuned index
   * Approximate k-nn search using an autotuned index. Finds k approximate
   * nearest neighbors from a data set X for a query point q. Because the index
   * is autotuned, no parameters other than a query point and an output are
   * required: k is preset, and the optimal vote count is used automatically.
   * The indices of k nearest neighbors are written to a buffer out, which has
   * to be preallocated to have at least length k. Optionally also the Euclidean
   * distances to these k nearest points are written to a buffer
   * out_distances. If there are less than k points in the candidate set,
   * -1 is written to the remaining locations of the output buffers.
   */

  /**
   * Approximate k-nn search using an autotuned index.
   *
   * @param q pointer to an array containing the query point
   * @param out output buffer (size = k) for the indices of k approximate
   * nearest neighbors
   * @param out_distances optional output buffer (size = k) for distances to k
   * approximate nearest neighbors
   * @param out_n_elected optional output parameter (size = 1) for the candidate
   * set size
   */
  void query(const float *q, int *out, float *out_distances = nullptr,
             int *out_n_elected = nullptr) const {
    if (index_type == normal) {
      throw std::logic_error(
          "The index is not autotuned: k and vote threshold "
          "has to be specified.");
    }

    if (index_type == autotuned_unpruned) {
      throw std::logic_error("The target recall level has to be set before making queries.");
    }

    query(q, k, votes, out, out_distances, out_n_elected);
  }

  /**
   * Approximate k-nn search using an autotuned index.
   *
   * @param q Eigen ref to the query point
   * @param out output buffer (size = k) for the indices of k approximate
   * nearest neighbors
   * @param out_distances optional output buffer (size = k) for distances to k
   * approximate nearest neighbors
   * @param out_n_elected optional output parameter (size = 1) for the candidate
   * set size
   */
  void query(const Eigen::Ref<const Eigen::VectorXf> &q, int *out, float *out_distances = nullptr,
             int *out_n_elected = nullptr) const {
    query(q.data(), out, out_distances, out_n_elected);
  }

  /**@}*/

  /** @name Exact k-nn search
   * Functions for fast exact k-nn search: find k nearest neighbors for a
   * query point q from a data set X_. The indices of k nearest neighbors are
   * written to a buffer out, which has to be preallocated to have at least
   * length k. Optionally also the Euclidean distances to these k nearest points
   * are written to a buffer out_distances. There are both static and member
   * versions.
   */

  /**
   * @param q_data pointer to an array containing the query point
   * @param X_data pointer to an array containing the data set
   * @param dim dimension of data
   * @param n_samples number of points in a data set
   * @param k number of neighbors searched for
   * @param out output buffer (size = k) for the indices of k nearest neighbors
   * @param out_distances optional output buffer (size = k) for the distances to
   * k nearest neighbors
   */
  static void exact_knn(const float *q_data, const float *X_data, int dim, int n_samples, int k,
                        int *out, float *out_distances = nullptr) {
    const Eigen::Map<const Eigen::MatrixXf> X(X_data, dim, n_samples);
    const Eigen::Map<const Eigen::VectorXf> q(q_data, dim);

    if (k < 1 || k > n_samples) {
      throw std::out_of_range("k must be positive and no greater than the sample size of data X.");
    }

    if (k == 1) {
      int best_idx = 0;
      float best_dist = (X.col(0) - q).squaredNorm();
      for (int i = 1; i < n_samples; ++i) {
        const float dist = (X.col(i) - q).squaredNorm();
        if (dist < best_dist) {
          best_dist = dist;
          best_idx = i;
        }
      }
      out[0] = best_idx;

      if (out_distances) out_distances[0] = std::sqrt(best_dist);

      return;
    }

    if (k <= n_samples / 8) {
      std::vector<std::pair<float, int>> heap;
      heap.reserve(k);
      for (int i = 0; i < k; ++i) {
        heap.emplace_back((X.col(i) - q).squaredNorm(), i);
      }
      std::make_heap(heap.begin(), heap.end());
      float threshold = heap.front().first;
      for (int i = k; i < n_samples; ++i) {
        const float dist = (X.col(i) - q).squaredNorm();
        if (dist < threshold) {
          std::pop_heap(heap.begin(), heap.end());
          heap.back() = {dist, i};
          std::push_heap(heap.begin(), heap.end());
          threshold = heap.front().first;
        }
      }
      std::sort_heap(heap.begin(), heap.end());

      for (int i = 0; i < k; ++i) out[i] = heap[i].second;

      if (out_distances) {
        for (int i = 0; i < k; ++i) out_distances[i] = std::sqrt(heap[i].first);
      }

      return;
    }

    Eigen::VectorXf distances(n_samples);

    for (int i = 0; i < n_samples; ++i) distances(i) = (X.col(i) - q).squaredNorm();

    Eigen::VectorXi idx(n_samples);
    std::iota(idx.data(), idx.data() + n_samples, 0);
    miniselect::pdqpartial_sort_branchless(
        idx.data(), idx.data() + k, idx.data() + n_samples,
        [&distances](int i1, int i2) { return distances(i1) < distances(i2); });

    for (int i = 0; i < k; ++i) out[i] = idx(i);

    if (out_distances) {
      for (int i = 0; i < k; ++i) out_distances[i] = std::sqrt(distances(idx(i)));
    }
  }

  /**
   * @param q Eigen ref to a query point
   * @param X Eigen ref to a data set
   * @param k number of neighbors searched for
   * @param out output buffer (size = k) for the indices of k nearest neighbors
   * @param out_distances optional output buffer (size = k) for the distances to
   * k nearest neighbors
   */
  static void exact_knn(const Eigen::Ref<const Eigen::VectorXf> &q,
                        const Eigen::Ref<const Eigen::MatrixXf> &X, int k, int *out,
                        float *out_distances = nullptr) {
    Mrpt::exact_knn(q.data(), X.data(), X.rows(), X.cols(), k, out, out_distances);
  }

  /**
   * @param q pointer to an array containing the query point
   * @param k number of neighbors searched for
   * @param out output buffer (size = k) for the indices of k nearest neighbors
   * @param out_distances optional output buffer (size = k) for the distances to
   * k nearest neighbors
   */
  void exact_knn(const float *q, int k, int *out, float *out_distances = nullptr) const {
    Mrpt::exact_knn(q, X.data(), dim, n_samples, k, out, out_distances);
  }

  /**
   * @param q pointer to an array containing the query point
   * @param k number of points searched for
   * @param out output buffer (size = k) for the indices of k nearest neighbors
   * @param out_distances optional output buffer (size = k) for the distances to
   * k nearest neighbors
   */
  void exact_knn(const Eigen::Ref<const Eigen::VectorXf> &q, int k, int *out,
                 float *out_distances = nullptr) const {
    Mrpt::exact_knn(q.data(), X.data(), dim, n_samples, k, out, out_distances);
  }

  /**@}*/

  /** @name Utility functions
   * Saving and loading an index and checking if it is already constructed.
   * Saving and loading work for both autotuned and non-autotuned indices, and
   * load() retrieves also the optimal parameters found by autotuning.
   * The same data set used to build a saved index has to be used to
   * construct the index into which it is loaded.
   */

  /**
   * Saves the index to a file.
   *
   * @param path - filepath to the output file.
   * @return true if saving succeeded, false otherwise.
   */
  bool save(const char *path) const {
    FILE *fd;
    if ((fd = fopen(path, "wb")) == NULL) return false;

    int i = index_type;
    fwrite(&i, sizeof(int), 1, fd);

    if (index_type == 2) {
      write_parameter_list(opt_pars, fd);
    }

    write_parameters(&par, fd);
    fwrite(&n_trees, sizeof(int), 1, fd);
    fwrite(&depth, sizeof(int), 1, fd);
    fwrite(&density, sizeof(float), 1, fd);

    fwrite(split_points.data(), sizeof(float), static_cast<size_t>(split_points.size()), fd);

    // save tree leaves
    for (int i = 0; i < n_trees; ++i) {
      int sz = tree_leaves[i].size();
      fwrite(&sz, sizeof(int), 1, fd);
      fwrite(&tree_leaves[i][0], sizeof(int), sz, fd);
    }

    // save random matrix
    if (density < 1) {
      int non_zeros = sparse_random_matrix.nonZeros();
      fwrite(&non_zeros, sizeof(int), 1, fd);
      for (int k = 0; k < sparse_random_matrix.outerSize(); ++k) {
        for (Eigen::SparseMatrix<float, Eigen::RowMajor>::InnerIterator it(sparse_random_matrix, k);
             it; ++it) {
          float val = it.value();
          int row = it.row(), col = it.col();
          fwrite(&row, sizeof(int), 1, fd);
          fwrite(&col, sizeof(int), 1, fd);
          fwrite(&val, sizeof(float), 1, fd);
        }
      }
    } else {
      fwrite(dense_random_matrix.data(), sizeof(float),
             static_cast<size_t>(dense_random_matrix.size()), fd);
    }

    fclose(fd);
    return true;
  }

  /**
   * Loads an index from a file.
   *
   * @param path filepath to the index file.
   * @return true if loading succeeded, false otherwise.
   */
  bool load(const char *path) {
    FILE *fd;
    if ((fd = fopen(path, "rb")) == NULL) return false;

    int i;
    fread(&i, sizeof(int), 1, fd);
    index_type = static_cast<itype>(i);
    if (index_type == autotuned_unpruned) {
      read_parameter_list(fd);
    }

    read_parameters(&par, fd);
    fread(&n_trees, sizeof(int), 1, fd);
    fread(&depth, sizeof(int), 1, fd);
    fread(&density, sizeof(float), 1, fd);

    n_pool = n_trees * depth;
    n_array = count_internal_nodes(depth);

    count_first_leaf_indices_all(leaf_first_indices_all, n_samples, depth);
    leaf_first_indices = leaf_first_indices_all[depth];

    split_points = Eigen::MatrixXf(n_array, n_trees);
    fread(split_points.data(), sizeof(float), static_cast<size_t>(split_points.size()), fd);

    // load tree leaves
    tree_leaves = std::vector<std::vector<int>>(n_trees);
    for (int i = 0; i < n_trees; ++i) {
      int sz;
      fread(&sz, sizeof(int), 1, fd);
      std::vector<int> leaves(sz);
      fread(&leaves[0], sizeof(int), sz, fd);
      tree_leaves[i] = leaves;
    }

    // load random matrix
    if (density < 1) {
      int non_zeros;
      fread(&non_zeros, sizeof(int), 1, fd);

      sparse_random_matrix = Eigen::SparseMatrix<float>(n_pool, dim);
      std::vector<Eigen::Triplet<float>> triplets;
      for (int k = 0; k < non_zeros; ++k) {
        int row, col;
        float val;
        fread(&row, sizeof(int), 1, fd);
        fread(&col, sizeof(int), 1, fd);
        fread(&val, sizeof(float), 1, fd);
        triplets.push_back(Eigen::Triplet<float>(row, col, val));
      }

      sparse_random_matrix.setFromTriplets(triplets.begin(), triplets.end());
      sparse_random_matrix.makeCompressed();
    } else {
      dense_random_matrix =
          Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>(n_pool, dim);
      fread(dense_random_matrix.data(), sizeof(float),
            static_cast<size_t>(dense_random_matrix.size()), fd);
    }

    fclose(fd);

    k = par.k;
    votes = par.votes;
    return true;
  }

  /**
   * Is the index is already constructed or not?
   *
   * @return - is the index empty?
   */
  bool empty() const { return n_trees == 0; }

  /**@}*/

  /** @name
   * Friend declarations for test fixtures. Tests are located at
   * https://github.com/vioshyvo/RP-test.
   */
  friend class MrptTest;
  friend class UtilityTest;

  /**@}*/

 private:
  static int count_internal_nodes(int tree_depth) { return (1 << tree_depth) - 1; }

  struct ProjectionIndex {
    float projection;
    int index;
  };

  struct ProjectionIndexReference {
    float *projection;
    int *index;

    operator ProjectionIndex() const { return {*projection, *index}; }

    ProjectionIndexReference &operator=(ProjectionIndex value) {
      *projection = value.projection;
      *index = value.index;
      return *this;
    }

    ProjectionIndexReference &operator=(const ProjectionIndexReference &other) {
      return *this = static_cast<ProjectionIndex>(other);
    }

    friend void swap(ProjectionIndexReference left, ProjectionIndexReference right) {
      std::swap(*left.projection, *right.projection);
      std::swap(*left.index, *right.index);
    }
  };

  class ProjectionIndexIterator {
   public:
    using iterator_category = std::random_access_iterator_tag;
    using value_type = ProjectionIndex;
    using difference_type = std::ptrdiff_t;
    using pointer = void;
    using reference = ProjectionIndexReference;

    ProjectionIndexIterator(float *projection, int *index)
        : projection_(projection), index_(index) {}

    reference operator*() const { return {projection_, index_}; }
    reference operator[](difference_type offset) const {
      return {projection_ + offset, index_ + offset};
    }

    ProjectionIndexIterator &operator++() {
      ++projection_;
      ++index_;
      return *this;
    }

    ProjectionIndexIterator operator++(int) {
      ProjectionIndexIterator copy = *this;
      ++*this;
      return copy;
    }

    ProjectionIndexIterator &operator--() {
      --projection_;
      --index_;
      return *this;
    }

    ProjectionIndexIterator operator--(int) {
      ProjectionIndexIterator copy = *this;
      --*this;
      return copy;
    }

    ProjectionIndexIterator &operator+=(difference_type offset) {
      projection_ += offset;
      index_ += offset;
      return *this;
    }

    ProjectionIndexIterator &operator-=(difference_type offset) { return *this += -offset; }

    friend ProjectionIndexIterator operator+(ProjectionIndexIterator iterator,
                                             difference_type offset) {
      iterator += offset;
      return iterator;
    }

    friend ProjectionIndexIterator operator+(difference_type offset,
                                             ProjectionIndexIterator iterator) {
      return iterator + offset;
    }

    friend ProjectionIndexIterator operator-(ProjectionIndexIterator iterator,
                                             difference_type offset) {
      iterator -= offset;
      return iterator;
    }

    friend difference_type operator-(ProjectionIndexIterator left, ProjectionIndexIterator right) {
      return left.projection_ - right.projection_;
    }

    friend bool operator==(ProjectionIndexIterator left, ProjectionIndexIterator right) {
      return left.projection_ == right.projection_;
    }

    friend bool operator!=(ProjectionIndexIterator left, ProjectionIndexIterator right) {
      return !(left == right);
    }

    friend bool operator<(ProjectionIndexIterator left, ProjectionIndexIterator right) {
      return left.projection_ < right.projection_;
    }

    friend bool operator>(ProjectionIndexIterator left, ProjectionIndexIterator right) {
      return right < left;
    }

    friend bool operator<=(ProjectionIndexIterator left, ProjectionIndexIterator right) {
      return !(right < left);
    }

    friend bool operator>=(ProjectionIndexIterator left, ProjectionIndexIterator right) {
      return !(left < right);
    }

   private:
    float *projection_;
    int *index_;
  };

  struct ProjectionIndexLess {
    bool operator()(ProjectionIndex left, ProjectionIndex right) const {
      return left.projection < right.projection;
    }
  };

  /**
   * Builds a random projection tree breadth-first. At each level the previous
   * projection row is reused as scratch space for projections ordered like the
   * current index vector.
   */
  void grow_tree(
      std::vector<int> &indices, int n_tree,
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> &tree_projections) {
    int *index_data = indices.data();

    for (int tree_level = 0; tree_level < depth; ++tree_level) {
      float *projections;
      if (tree_level == 0) {
        projections = tree_projections.data();
      } else {
        projections = tree_projections.data() + (tree_level - 1) * n_samples;
        const float *source = tree_projections.data() + tree_level * n_samples;
        for (int sample = 0; sample < n_samples; ++sample)
          projections[sample] = source[index_data[sample]];
      }

      const std::vector<int> &first_indices = leaf_first_indices_all[tree_level];
      const int first_node = (1 << tree_level) - 1;
      const int n_nodes = 1 << tree_level;

      for (int node = 0; node < n_nodes; ++node) {
        const int begin = first_indices[node];
        const int end = first_indices[node + 1];
        const int n = end - begin;
        const int mid = end - n / 2;

        ProjectionIndexIterator first(projections + begin, index_data + begin);
        miniselect::pdqselect_branchless(first, first + n / 2, first + n, ProjectionIndexLess());

        if (n % 2) {
          split_points(first_node + node, n_tree) = projections[mid - 1];
        } else {
          const float left = *std::max_element(projections + begin, projections + mid);
          split_points(first_node + node, n_tree) = (projections[mid] + left) / 2.0f;
        }
      }
    }
  }

  /**
   * Find k nearest neighbors from data for the query point
   */
  void exact_knn(const Eigen::Map<const Eigen::VectorXf> &q, int k, const Eigen::VectorXi &indices,
                 int n_elected, int *out, float *out_distances = nullptr) const {
    if (!n_elected) {
      for (int i = 0; i < k; ++i) out[i] = -1;

      if (out_distances) {
        for (int i = 0; i < k; ++i) out_distances[i] = -1;
      }

      return;
    }

    if (k == 1) {
      int best_idx = indices(0);
      float best_dist = (X.col(best_idx) - q).squaredNorm();
      for (int i = 1; i < n_elected; ++i) {
        const int cand = indices(i);
        const float dist = (X.col(cand) - q).squaredNorm();
        if (dist < best_dist) {
          best_dist = dist;
          best_idx = cand;
        }
      }
      out[0] = best_idx;

      if (out_distances) out_distances[0] = std::sqrt(best_dist);

      return;
    }

    if (n_elected > k && k <= n_elected / 8) {
      std::vector<std::pair<float, int>> heap;
      heap.reserve(k);
      for (int i = 0; i < k; ++i) {
        const int cand = indices(i);
        heap.emplace_back((X.col(cand) - q).squaredNorm(), cand);
      }
      std::make_heap(heap.begin(), heap.end());
      float threshold = heap.front().first;
      for (int i = k; i < n_elected; ++i) {
        const int cand = indices(i);
        const float dist = (X.col(cand) - q).squaredNorm();
        if (dist < threshold) {
          std::pop_heap(heap.begin(), heap.end());
          heap.back() = {dist, cand};
          std::push_heap(heap.begin(), heap.end());
          threshold = heap.front().first;
        }
      }
      std::sort_heap(heap.begin(), heap.end());

      for (int i = 0; i < k; ++i) out[i] = heap[i].second;

      if (out_distances) {
        for (int i = 0; i < k; ++i) out_distances[i] = std::sqrt(heap[i].first);
      }

      return;
    }

    Eigen::VectorXf distances(n_elected);

    for (int i = 0; i < n_elected; ++i) distances(i) = (X.col(indices(i)) - q).squaredNorm();

    int n_to_sort = n_elected > k ? k : n_elected;
    Eigen::VectorXi idx(n_elected);
    std::iota(idx.data(), idx.data() + n_elected, 0);
    miniselect::pdqpartial_sort_branchless(
        idx.data(), idx.data() + n_to_sort, idx.data() + n_elected,
        [&distances](int i1, int i2) { return distances(i1) < distances(i2); });

    for (int i = 0; i < k; ++i) out[i] = i < n_elected ? indices(idx(i)) : -1;

    if (out_distances) {
      for (int i = 0; i < k; ++i)
        out_distances[i] = i < n_elected ? std::sqrt(distances(idx(i))) : -1;
    }
  }

  void prune(double target_recall) {
    if (target_recall < 0.0 - epsilon || target_recall > 1.0 + epsilon) {
      throw std::out_of_range("Target recall must be on the interval [0,1].");
    }

    par = parameters(target_recall);
    if (!par.n_trees) {
      return;
    }

    int depth_max = depth;

    n_trees = par.n_trees;
    depth = par.depth;
    votes = par.votes;
    n_pool = depth * n_trees;
    n_array = count_internal_nodes(depth);

    tree_leaves.resize(n_trees);
    tree_leaves.shrink_to_fit();
    split_points.conservativeResize(n_array, n_trees);
    leaf_first_indices = leaf_first_indices_all[depth];

    if (density < 1) {
      Eigen::SparseMatrix<float, Eigen::RowMajor> srm_new(n_pool, dim);
      for (int n_tree = 0; n_tree < n_trees; ++n_tree)
        srm_new.middleRows(n_tree * depth, depth) =
            sparse_random_matrix.middleRows(n_tree * depth_max, depth);
      sparse_random_matrix = srm_new;
    } else {
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> drm_new(n_pool, dim);
      for (int n_tree = 0; n_tree < n_trees; ++n_tree)
        drm_new.middleRows(n_tree * depth, depth) =
            dense_random_matrix.middleRows(n_tree * depth_max, depth);
      dense_random_matrix = drm_new;
    }

    index_type = autotuned;
  }

  void count_elected(const Eigen::VectorXf &q, const Eigen::Map<Eigen::VectorXi> &exact,
                     int votes_max, std::vector<Eigen::MatrixXd> &recalls,
                     std::vector<Eigen::MatrixXd> &cs_sizes) const {
    Eigen::VectorXf projected_query(n_pool);
    if (density < 1)
      projected_query.noalias() = sparse_random_matrix * q;
    else
      projected_query.noalias() = dense_random_matrix * q;

    int depth_min = depth - recalls.size() + 1;
    std::vector<std::vector<int>> start_indices(n_trees);

    for (int n_tree = 0; n_tree < n_trees; ++n_tree) {
      start_indices[n_tree] = std::vector<int>(depth - depth_min + 1);
      int idx_tree = 0;
      for (int d = 0; d < depth; ++d) {
        const int j = n_tree * depth + d;
        const int idx_left = 2 * idx_tree + 1;
        const int idx_right = idx_left + 1;
        const float split_point = split_points(idx_tree, n_tree);
        if (projected_query(j) <= split_point) {
          idx_tree = idx_left;
        } else {
          idx_tree = idx_right;
        }
        if (d >= depth_min - 1)
          start_indices[n_tree][d - depth_min + 1] = idx_tree - (1 << (d + 1)) + 1;
      }
    }

    const int *exact_begin = exact.data();
    const int *exact_end = exact.data() + exact.size();

    for (int depth_crnt = depth_min; depth_crnt <= depth; ++depth_crnt) {
      Eigen::VectorXi votes = Eigen::VectorXi::Zero(n_samples);
      const std::vector<int> &leaf_first_indices = leaf_first_indices_all[depth_crnt];

      Eigen::MatrixXd recall(votes_max, n_trees);
      Eigen::MatrixXd candidate_set_size(votes_max, n_trees);
      recall.col(0) = Eigen::VectorXd::Zero(votes_max);
      candidate_set_size.col(0) = Eigen::VectorXd::Zero(votes_max);

      // count votes
      for (int n_tree = 0; n_tree < n_trees; ++n_tree) {
        std::vector<int> &found_leaves = start_indices[n_tree];

        if (n_tree) {
          recall.col(n_tree) = recall.col(n_tree - 1);
          candidate_set_size.col(n_tree) = candidate_set_size.col(n_tree - 1);
        }

        int leaf_begin = leaf_first_indices[found_leaves[depth_crnt - depth_min]];
        int leaf_end = leaf_first_indices[found_leaves[depth_crnt - depth_min] + 1];

        const std::vector<int> &indices = tree_leaves[n_tree];
        for (int i = leaf_begin; i < leaf_end; ++i) {
          int idx = indices[i];
          int v = ++votes(idx);
          if (v <= votes_max) {
            candidate_set_size(v - 1, n_tree)++;
            if (std::binary_search(exact_begin, exact_end, idx)) recall(v - 1, n_tree)++;
          }
        }
      }

      recalls[depth_crnt - depth_min] = recall;
      cs_sizes[depth_crnt - depth_min] = candidate_set_size;
    }
  }

  /**
   * Builds a random sparse matrix for use in random projection. The components
   * of the matrix are drawn from the distribution
   *
   *       0 w.p. 1 - a
   * N(0, 1) w.p. a
   *
   * where a = density.
   */
  static void build_sparse_random_matrix(
      Eigen::SparseMatrix<float, Eigen::RowMajor> &sparse_random_matrix, int n_row, int n_col,
      float density, int seed = 0) {
    sparse_random_matrix = Eigen::SparseMatrix<float, Eigen::RowMajor>(n_row, n_col);

    std::random_device rd;
    int s = seed ? seed : rd();
    std::mt19937 gen(s);
    std::uniform_real_distribution<float> uni_dist(0, 1);
    std::normal_distribution<float> norm_dist(0, 1);

    std::vector<Eigen::Triplet<float>> triplets;
    for (int j = 0; j < n_row; ++j) {
      for (int i = 0; i < n_col; ++i) {
        if (uni_dist(gen) > density) continue;
        triplets.push_back(Eigen::Triplet<float>(j, i, norm_dist(gen)));
      }
    }

    sparse_random_matrix.setFromTriplets(triplets.begin(), triplets.end());
    sparse_random_matrix.makeCompressed();
  }

  /*
   * Builds a random dense matrix for use in random projection. The components
   * of the matrix are drawn from the standard normal distribution.
   */
  static void build_dense_random_matrix(
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> &dense_random_matrix,
      int n_row, int n_col, int seed = 0) {
    dense_random_matrix =
        Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>(n_row, n_col);

    std::random_device rd;
    int s = seed ? seed : rd();
    std::mt19937 gen(s);
    std::normal_distribution<float> normal_dist(0, 1);

    std::generate(dense_random_matrix.data(),
                  dense_random_matrix.data() + dense_random_matrix.size(),
                  [&normal_dist, &gen] { return normal_dist(gen); });
  }

  void compute_exact(const Eigen::Map<const Eigen::MatrixXf> &Q, Eigen::MatrixXi &out_exact,
                     const std::vector<int> &indices_test = {}) const {
    int n_test = Q.cols();

    Eigen::VectorXi idx(n_samples);
    std::iota(idx.data(), idx.data() + n_samples, 0);

    for (int i = 0; i < n_test; ++i) {
      const Eigen::Index query_offset =
          static_cast<Eigen::Index>(i) * static_cast<Eigen::Index>(dim);
      const Eigen::Index output_offset =
          static_cast<Eigen::Index>(i) * static_cast<Eigen::Index>(k);
      if (!indices_test.empty()) {
        (void)std::remove(idx.data(), idx.data() + n_samples, indices_test[i]);
      }
      exact_knn(Eigen::Map<const Eigen::VectorXf>(Q.data() + query_offset, dim), k, idx,
                (indices_test.empty() ? n_samples : n_samples - 1),
                out_exact.data() + output_offset);
      std::sort(out_exact.data() + output_offset, out_exact.data() + output_offset + k);
      if (!indices_test.empty()) {
        idx[n_samples - 1] = indices_test[i];
      }
    }
  }

  static bool is_faster(const Mrpt_Parameters &par1, const Mrpt_Parameters &par2) {
    return par1.estimated_qtime < par2.estimated_qtime;
  }

  void vote(const Eigen::VectorXf &projected_query, int vote_threshold, Eigen::VectorXi &elected,
            int &n_elected, int n_trees, int depth_crnt) {
    std::vector<int> found_leaves(n_trees);
    const std::vector<int> &leaf_first_indices = leaf_first_indices_all[depth_crnt];

    for (int n_tree = 0; n_tree < n_trees; ++n_tree) {
      int idx_tree = 0;
      for (int d = 0; d < depth_crnt; ++d) {
        const int j = n_tree * depth + d;
        const int idx_left = 2 * idx_tree + 1;
        const int idx_right = idx_left + 1;
        const float split_point = split_points(idx_tree, n_tree);
        if (projected_query(j) <= split_point) {
          idx_tree = idx_left;
        } else {
          idx_tree = idx_right;
        }
      }
      found_leaves[n_tree] = idx_tree - (1 << depth_crnt) + 1;
    }

    int max_leaf_size = n_samples / (1 << depth_crnt) + 1;
    elected = Eigen::VectorXi(n_trees * max_leaf_size);
    Eigen::VectorXi votes = Eigen::VectorXi::Zero(n_samples);

    // count votes
    for (int n_tree = 0; n_tree < n_trees; ++n_tree) {
      int leaf_begin = leaf_first_indices[found_leaves[n_tree]];
      int leaf_end = leaf_first_indices[found_leaves[n_tree] + 1];
      const std::vector<int> &indices = tree_leaves[n_tree];
      for (int i = leaf_begin; i < leaf_end; ++i) {
        int idx = indices[i];
        if (++votes(idx) == vote_threshold) elected(n_elected++) = idx;
      }
    }
  }

  std::pair<double, double> fit_projection_times(const Eigen::Map<const Eigen::MatrixXf> &Q,
                                                 std::vector<int> &exact_x) {
    std::vector<double> projection_times, projection_x;
    long double idx_sum = 0;

    std::vector<int> tested_trees{1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50};
    generate_x(tested_trees, n_trees, 10, n_trees);

    for (int d = depth_min; d <= depth; ++d) {
      for (int i = 0; i < (int)tested_trees.size(); ++i) {
        int t = tested_trees[i];
        int n_random_vectors = t * d;
        projection_x.push_back(n_random_vectors);
        Eigen::SparseMatrix<float, Eigen::RowMajor> sparse_mat;
        Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> dense_mat;

        if (density < 1) {
          build_sparse_random_matrix(sparse_mat, n_random_vectors, dim, density);
        } else {
          build_dense_random_matrix(dense_mat, n_random_vectors, dim);
        }

        const auto start_proj = std::chrono::steady_clock::now();
        Eigen::VectorXf projected_query(n_random_vectors);

        if (density < 1) {
          projected_query.noalias() = sparse_mat * Q.col(0);
        } else {
          projected_query.noalias() = dense_mat * Q.col(0);
        }

        const auto end_proj = std::chrono::steady_clock::now();
        projection_times.push_back(std::chrono::duration<double>(end_proj - start_proj).count());
        idx_sum += projected_query.norm();

        int votes_index = votes_max < t ? votes_max : t;
        for (int v = 1; v <= votes_index; ++v) {
          int cs_size = get_candidate_set_size(t, d, v);
          if (cs_size > 0) exact_x.push_back(cs_size);
        }
      }
    }

    // use results to ensure that the compiler does not optimize away the timed
    // code.
    projection_x[0] += idx_sum > 1.0 ? 0.0000 : 0.0001;
    return fit_theil_sen(projection_x, projection_times);
  }

  std::vector<std::map<int, std::pair<double, double>>> fit_voting_times(
      const Eigen::Map<const Eigen::MatrixXf> &Q) {
    int n_test = Q.cols();

    std::random_device rd;
    std::mt19937 rng(rd());
    std::uniform_int_distribution<int> uni(0, n_test - 1);

    std::vector<int> tested_trees{1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50};
    generate_x(tested_trees, n_trees, 10, n_trees);
    std::vector<int> vote_thresholds_x{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    generate_x(vote_thresholds_x, votes_max, 10, votes_max);

    beta_voting = std::vector<std::map<int, std::pair<double, double>>>();

    for (int d = depth_min; d <= depth; ++d) {
      std::map<int, std::pair<double, double>> beta;
      for (const auto &v : vote_thresholds_x) {
        long double idx_sum = 0;
        std::vector<double> voting_times, voting_x;

        for (int i = 0; i < (int)tested_trees.size(); ++i) {
          int t = tested_trees[i];
          int n_el = 0;
          Eigen::VectorXi elected;
          auto ri = uni(rng);

          Eigen::VectorXf projected_query(n_trees * depth);
          if (density < 1) {
            projected_query.noalias() = sparse_random_matrix * Q.col(ri);
          } else {
            projected_query.noalias() = dense_random_matrix * Q.col(ri);
          }

          const auto start_voting = std::chrono::steady_clock::now();
          vote(projected_query, v, elected, n_el, t, d);
          const auto end_voting = std::chrono::steady_clock::now();

          voting_times.push_back(std::chrono::duration<double>(end_voting - start_voting).count());
          voting_x.push_back(t);
          for (int i = 0; i < n_el; ++i) idx_sum += elected(i);
        }
        voting_x[0] += idx_sum > 1.0 ? 0.0 : 0.00001;
        beta[v] = fit_theil_sen(voting_x, voting_times);
      }
      beta_voting.push_back(beta);
    }

    return beta_voting;
  }

  static void generate_x(std::vector<int> &x, int max_generated, int n_tested, int max_val) {
    n_tested = max_generated > n_tested ? n_tested : max_val;
    int increment = max_generated / n_tested;
    for (int i = 1; i <= n_tested; ++i) {
      if (std::find(x.begin(), x.end(), i * increment) == x.end() &&
          i * increment <= max_generated) {
        x.push_back(i * increment);
      }
    }

    auto end = std::remove_if(x.begin(), x.end(), [max_val](int t) { return t > max_val; });
    x.erase(end, x.end());
  }

  std::pair<double, double> fit_exact_times(const Eigen::Map<const Eigen::MatrixXf> &Q) {
    std::vector<int> s_tested{1, 2, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 500};
    generate_x(s_tested, n_samples / 20, 20, n_samples);

    int n_test = Q.cols();
    std::vector<double> exact_times;
    long double idx_sum = 0;

    std::random_device rd;
    std::mt19937 rng(rd());
    std::uniform_int_distribution<int> uni(0, n_test - 1);
    std::uniform_int_distribution<int> uni2(0, n_samples - 1);

    std::vector<double> ex;
    int n_sim = 20;
    for (int i = 0; i < (int)s_tested.size(); ++i) {
      double mean_exact_time = 0;
      int s_size = s_tested[i];
      ex.push_back(s_size);

      for (int m = 0; m < n_sim; ++m) {
        auto ri = uni(rng);
        Eigen::VectorXi elected(s_size);
        for (int j = 0; j < elected.size(); ++j) elected(j) = uni2(rng);

        const auto start_exact = std::chrono::steady_clock::now();
        std::vector<int> res(k);
        const Eigen::Index query_offset =
            static_cast<Eigen::Index>(ri) * static_cast<Eigen::Index>(dim);
        exact_knn(Eigen::Map<const Eigen::VectorXf>(Q.data() + query_offset, dim), k, elected,
                  s_size, &res[0]);
        const auto end_exact = std::chrono::steady_clock::now();
        mean_exact_time += std::chrono::duration<double>(end_exact - start_exact).count();

        for (int l = 0; l < k; ++l) idx_sum += res[l];
      }
      mean_exact_time /= n_sim;
      exact_times.push_back(mean_exact_time);
    }

    ex[0] += idx_sum > 1.0 ? 0.0 : 0.00001;
    return fit_theil_sen(ex, exact_times);
  }

  std::set<Mrpt_Parameters, decltype(is_faster) *> list_parameters(
      const std::vector<Eigen::MatrixXd> &recalls) {
    std::set<Mrpt_Parameters, decltype(is_faster) *> pars(is_faster);
    std::vector<Eigen::MatrixXd> query_times(depth - depth_min + 1);
    for (int d = depth_min; d <= depth; ++d) {
      Eigen::MatrixXd query_time = Eigen::MatrixXd::Zero(votes_max, n_trees);

      for (int t = 1; t <= n_trees; ++t) {
        int votes_index = votes_max < t ? votes_max : t;
        for (int v = 1; v <= votes_index; ++v) {
          double qt = get_query_time(t, d, v);
          query_time(v - 1, t - 1) = qt;
          Mrpt_Parameters p;
          p.n_trees = t;
          p.depth = d;
          p.votes = v;
          p.k = k;
          p.estimated_qtime = qt;
          p.estimated_recall = recalls[d - depth_min](v - 1, t - 1);
          pars.insert(p);
        }
      }

      query_times[d - depth_min] = query_time;
    }

    return pars;
  }

  std::set<Mrpt_Parameters, decltype(is_faster) *> pareto_frontier(
      const std::set<Mrpt_Parameters, decltype(is_faster) *> &pars) {
    opt_pars = std::set<Mrpt_Parameters, decltype(is_faster) *>(is_faster);
    double best_recall = -1.0;
    for (const auto &p : pars) {  // compute pareto frontier for query times and recalls
      if (p.estimated_recall > best_recall) {
        opt_pars.insert(p);
        best_recall = p.estimated_recall;
      }
    }

    return opt_pars;
  }

  void fit_times(const Eigen::Map<const Eigen::MatrixXf> &Q) {
    std::vector<int> exact_x;
    beta_projection = fit_projection_times(Q, exact_x);
    beta_voting = fit_voting_times(Q);
    beta_exact = fit_exact_times(Q);
  }

  static std::pair<double, double> fit_theil_sen(const std::vector<double> &x,
                                                 const std::vector<double> &y) {
    int n = x.size();
    std::vector<double> slopes;
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        if (i != j) slopes.push_back((y[j] - y[i]) / (x[j] - x[i]));
      }
    }

    int n_slopes = slopes.size();
    miniselect::pdqselect_branchless(slopes.begin(), slopes.begin() + n_slopes / 2, slopes.end());
    double slope = *(slopes.begin() + n_slopes / 2);

    std::vector<double> residuals(n);
    for (int i = 0; i < n; ++i) residuals[i] = y[i] - slope * x[i];

    miniselect::pdqselect_branchless(residuals.begin(), residuals.begin() + n / 2, residuals.end());
    double intercept = *(residuals.begin() + n / 2);

    return std::make_pair(intercept, slope);
  }

  void write_parameters(const Mrpt_Parameters *p, FILE *fd) const {
    if (!fd) {
      return;
    }

    fwrite(&p->n_trees, sizeof(int), 1, fd);
    fwrite(&p->depth, sizeof(int), 1, fd);
    fwrite(&p->votes, sizeof(int), 1, fd);
    fwrite(&p->k, sizeof(int), 1, fd);
    fwrite(&p->estimated_qtime, sizeof(double), 1, fd);
    fwrite(&p->estimated_recall, sizeof(double), 1, fd);
  }

  void read_parameters(Mrpt_Parameters *p, FILE *fd) {
    fread(&p->n_trees, sizeof(int), 1, fd);
    fread(&p->depth, sizeof(int), 1, fd);
    fread(&p->votes, sizeof(int), 1, fd);
    fread(&p->k, sizeof(int), 1, fd);
    fread(&p->estimated_qtime, sizeof(double), 1, fd);
    fread(&p->estimated_recall, sizeof(double), 1, fd);
  }

  void write_parameter_list(const std::set<Mrpt_Parameters, decltype(is_faster) *> &pars,
                            FILE *fd) const {
    if (!fd) {
      return;
    }

    int par_sz = pars.size();
    fwrite(&par_sz, sizeof(int), 1, fd);

    for (const auto p : pars) write_parameters(&p, fd);
  }

  void read_parameter_list(FILE *fd) {
    if (!fd) {
      return;
    }

    opt_pars = std::set<Mrpt_Parameters, decltype(is_faster) *>(is_faster);
    int par_sz = 0;
    fread(&par_sz, sizeof(int), 1, fd);

    for (int i = 0; i < par_sz; ++i) {
      Mrpt_Parameters p;
      read_parameters(&p, fd);
      opt_pars.insert(p);
    }
  }

  Mrpt_Parameters parameters(double target_recall) const {
    double tr = target_recall - epsilon;
    for (const auto &p : opt_pars) {
      if (p.estimated_recall > tr) {
        return p;
      }
    }

    if (!opt_pars.empty()) {
      return *(opt_pars.rbegin());
    }

    return Mrpt_Parameters();
  }

  /**
   * Computes the leaf sizes of a tree assuming a median split and that
   * when the number points is odd, the extra point is always assigned to
   * to the left branch.
   */
  static void count_leaf_sizes(int n, int level, int tree_depth, std::vector<int> &out_leaf_sizes) {
    if (level == tree_depth) {
      out_leaf_sizes.push_back(n);
      return;
    }

    count_leaf_sizes(n - n / 2, level + 1, tree_depth, out_leaf_sizes);
    count_leaf_sizes(n / 2, level + 1, tree_depth, out_leaf_sizes);
  }

  /**
   * Computes indices of the first elements of leaves in a vector containing
   * all the leaves of a tree concatenated. Assumes that median split is used
   * and when the number points is odd, the extra point is always assigned to
   * the left branch.
   */
  static void count_first_leaf_indices(std::vector<int> &indices, int n, int depth) {
    std::vector<int> leaf_sizes;
    count_leaf_sizes(n, 0, depth, leaf_sizes);

    indices = std::vector<int>(leaf_sizes.size() + 1);
    indices[0] = 0;
    for (int i = 0; i < (int)leaf_sizes.size(); ++i) indices[i + 1] = indices[i] + leaf_sizes[i];
  }

  static void count_first_leaf_indices_all(std::vector<std::vector<int>> &indices, int n,
                                           int depth_max) {
    for (int d = 0; d <= depth_max; ++d) {
      std::vector<int> idx;
      count_first_leaf_indices(idx, n, d);
      indices.push_back(idx);
    }
  }

  static double predict_theil_sen(double x, std::pair<double, double> beta) {
    return beta.first + beta.second * x;
  }

  double get_candidate_set_size(int tree, int depth, int v) const {
    return cs_sizes[depth - depth_min](v - 1, tree - 1);
  }

  double get_projection_time(int n_trees, int depth, int v) const {
    return predict_theil_sen(n_trees * depth, beta_projection);
  }

  double get_voting_time(int n_trees, int depth, int v) const {
    const std::map<int, std::pair<double, double>> &beta = beta_voting[depth - depth_min];

    if (v <= 0 || beta.empty()) {
      return 0.0;
    }

    for (const auto &b : beta) {
      if (v <= b.first) {
        return predict_theil_sen(n_trees, b.second);
      }
    }

    return predict_theil_sen(n_trees, beta.rbegin()->second);
  }

  double get_exact_time(int n_trees, int depth, int v) const {
    return predict_theil_sen(get_candidate_set_size(n_trees, depth, v), beta_exact);
  }

  double get_query_time(int tree, int depth, int v) const {
    return get_projection_time(tree, depth, v) + get_voting_time(tree, depth, v) +
           get_exact_time(tree, depth, v);
  }

  std::vector<int> sample_indices(int n_test, int seed = 0) const {
    std::random_device rd;
    int s = seed ? seed : rd();
    std::mt19937 gen(s);

    std::vector<int> indices_data(n_samples);
    std::iota(indices_data.begin(), indices_data.end(), 0);
    std::shuffle(indices_data.begin(), indices_data.end(), gen);
    return std::vector<int>(indices_data.begin(), indices_data.begin() + n_test);
  }

  Eigen::MatrixXf subset(const std::vector<int> &indices) const {
    int n_test = indices.size();
    Eigen::MatrixXf Q = Eigen::MatrixXf(dim, n_test);
    for (int i = 0; i < n_test; ++i) Q.col(i) = X.col(indices[i]);

    return Q;
  }

  const Eigen::Map<const Eigen::MatrixXf> X;  // the data matrix
  Eigen::MatrixXf split_points;               // all split points in all trees
  std::vector<std::vector<int>> tree_leaves;  // contains all leaves of all trees
  Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
      dense_random_matrix;  // random vectors needed for all the RP-trees
  Eigen::SparseMatrix<float, Eigen::RowMajor>
      sparse_random_matrix;  // random vectors needed for all the RP-trees
  std::vector<std::vector<int>> leaf_first_indices_all;  // first indices for each level
  std::vector<int> leaf_first_indices;  // first indices of each leaf of tree in tree_leaves

  const int n_samples;  // sample size of data
  const int dim;        // dimension of data
  Mrpt_Parameters par;
  int n_trees = 0;       // number of RP-trees
  int depth = 0;         // depth of an RP-tree with median split
  float density = -1.0;  // expected ratio of non-zero components in a projection matrix
  int n_pool = 0;        // amount of random vectors needed for all the RP-trees
  int n_array = 0;       // number of internal nodes in one RP-tree
  int votes = 0;         // optimal number of votes to use
  int k = 0;
  enum itype { normal, autotuned, autotuned_unpruned };
  itype index_type = normal;

  // Member variables used in autotuning:
  int depth_min = 0;
  int votes_max = 0;
  const double epsilon = 0.0001;  // error bound for comparisons of recall levels
  std::vector<Eigen::MatrixXd> cs_sizes;
  std::pair<double, double> beta_projection, beta_exact;
  std::vector<std::map<int, std::pair<double, double>>> beta_voting;
  std::set<Mrpt_Parameters, decltype(is_faster) *> opt_pars;
};

#endif  // CPP_MRPT_H_
