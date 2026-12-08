/*
 * =====================================================================================
 *
 *       Filename:  MathEngine.h
 *
 *    Description:  TnsrLang Interpreter Engine Component
 *
 *        Version:  1.0
 *        Created:  2026-06-20
 *       Revision:  none
 *       Compiler:  clang++
 *
 *         Author:  tenri69
 *   Organization:  TnsrLang Open Source
 *
 * =====================================================================================
 */

#pragma once

#include <vector>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <memory>
#include <functional>

namespace tnsr {

/**
 * @brief TensorImpl is the core data structure holding N-Dimensional tensor data.
 * It manages the forward data, the gradients for backpropagation, and the computation graph.
 */
struct TensorImpl {
    std::vector<size_t> shape;
    std::vector<double> data;
    std::vector<double> grad;
    
    size_t rows() const { return shape.size() > 0 ? shape[0] : 1; }
    size_t cols() const { return shape.size() > 1 ? shape[1] : 1; }
    
    // Optional string metadata (used for StringExpr arguments such as labels)
    std::string label;
    bool is_string = false;

    // Lazy Adam optimizer state (allocated only when AdamStep is called)
    std::vector<double> adam_m;
    std::vector<double> adam_v;
    size_t adam_t = 0;

    // AutoGrad
    std::vector<std::shared_ptr<TensorImpl>> parents;
    std::function<void()> backward_op;

    void ensure_grad() {
        if (grad.size() != data.size()) {
            grad.assign(data.size(), 0.0);
        }
    }

    TensorImpl(const std::vector<size_t>& s) : shape(s) {
        size_t num = 1;
        for (auto d : shape) num *= d;
        data.assign(num, 0.0);
    }
    
    TensorImpl(const std::vector<size_t>& s, const std::vector<double>& vals) : shape(s), data(vals) {
        size_t num = 1;
        for (auto d : shape) num *= d;
        if (vals.size() != num) {
            throw std::invalid_argument("Size of values does not match shape dimensions");
        }
    }
};

/**
 * @brief Tensor is a lightweight wrapper around std::shared_ptr<TensorImpl>.
 * It acts as the primary interface for all mathematical operations and AutoGrad.
 * Using a shared_ptr ensures that the computation graph stays alive as long as 
 * any tensor references it.
 */
class Tensor {
public:
    std::shared_ptr<TensorImpl> impl;

    Tensor() : impl(nullptr) {}
    Tensor(const std::vector<size_t>& shape) : impl(std::make_shared<TensorImpl>(shape)) {}
    Tensor(const std::vector<size_t>& shape, const std::vector<double>& vals) : impl(std::make_shared<TensorImpl>(shape, vals)) {}
    Tensor(size_t r, size_t c) : impl(std::make_shared<TensorImpl>(std::vector<size_t>{r, c})) {}
    Tensor(size_t r, size_t c, const std::vector<double>& vals) : impl(std::make_shared<TensorImpl>(std::vector<size_t>{r, c}, vals)) {}
    Tensor(std::shared_ptr<TensorImpl> impl) : impl(impl) {}

    static Tensor FromString(const std::string& str) {
        Tensor t(1, 1, {0.0});
        t.impl->label = str;
        t.impl->is_string = true;
        return t;
    }

    size_t rows() const { return impl->shape.size() > 0 ? impl->shape[0] : 1; }
    size_t cols() const { return impl->shape.size() > 1 ? impl->shape[1] : 1; }

    double get(size_t r, size_t c) const { return impl->data[r * cols() + c]; }
    void set(size_t r, size_t c, double val) { impl->data[r * cols() + c] = val; }
    
    double get_grad(size_t r, size_t c) const {
        if (impl->grad.empty()) return 0.0;
        return impl->grad[r * cols() + c];
    }
    void set_grad(size_t r, size_t c, double val) {
        impl->ensure_grad();
        impl->grad[r * cols() + c] = val;
    }

    Tensor operator+(const Tensor& other) const;
    Tensor operator-(const Tensor& other) const;
    Tensor operator*(const Tensor& other) const; // Element-wise multiplication
    Tensor operator*(double scalar) const;
    Tensor operator/(const Tensor& other) const;

    Tensor get_row(size_t index) const;

    void print(std::ostream& out = std::cout) const;
    void print_grad(std::ostream& out = std::cout) const;
    void backward();
};

/**
 * @brief Performs Matrix Multiplication (or batched dot product) between two tensors.
 */
Tensor DotProduct(const Tensor& a, const Tensor& b);

/**
 * @brief Rectified Linear Unit activation function. f(x) = max(0, x)
 */
Tensor ReLU(const Tensor& a);

/**
 * @brief Sigmoid activation function. f(x) = 1 / (1 + e^-x)
 */
Tensor Sigmoid(const Tensor& a);
Tensor Softmax(const Tensor& a);
Tensor Transpose(const Tensor& a);

void SaveTensor(const Tensor& t, const std::string& filename);
Tensor LoadTensor(const std::string& filename);
Tensor LoadCSV(const std::string& filename);
Tensor RandomMatrix(size_t rows, size_t cols);
Tensor RandUniform(size_t rows, size_t cols);
Tensor Concat(const std::vector<Tensor>& tensors, size_t axis = 1);
Tensor AdamStep(Tensor w, double lr, double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8);

/**
 * @brief Slices a tensor to extract a submatrix.
 */
Tensor Slice(const Tensor& a, size_t row_start, size_t row_end, size_t col_start, size_t col_end);

/**
 * @brief Converts a 1D tensor of class labels into a 2D one-hot encoded matrix.
 */
Tensor OneHot(const Tensor& labels, size_t num_classes);

/**
 * @brief Computes Softmax probabilities and Cross-Entropy Loss in a single, numerically stable step.
 * Returns a 1x1 scalar tensor containing the average loss.
 */
Tensor CrossEntropyLoss(const Tensor& logits, const Tensor& targets);

// --- Neural Network Debugger Primitives ---

struct TensorHealthReport {
    size_t rows = 0;
    size_t cols = 0;
    size_t total_elements = 0;
    size_t nan_count = 0;
    size_t inf_count = 0;
    size_t zero_count = 0;
    double min_val = 0.0;
    double max_val = 0.0;
    double mean_val = 0.0;
    double std_val = 0.0;
    
    bool has_grad = false;
    size_t grad_nan_count = 0;
    size_t grad_inf_count = 0;
    double grad_min = 0.0;
    double grad_max = 0.0;
    double grad_norm = 0.0;

    bool is_healthy() const {
        return nan_count == 0 && inf_count == 0 && grad_nan_count == 0 && grad_inf_count == 0;
    }
};

TensorHealthReport CheckHealth(const Tensor& t);
void PrintHealthReport(const Tensor& t, const std::string& label = "Tensor", std::ostream& out = std::cout);
bool AssertHealthy(const Tensor& t, const std::string& label = "Tensor");
double ComputeGradNorm(const Tensor& t);
double ComputeDeadRatio(const Tensor& t);
Tensor ClipGradNorm(const Tensor& t, double max_norm);

} // namespace tnsr
