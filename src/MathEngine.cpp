/*
 * =====================================================================================
 *
 *       Filename:  MathEngine.cpp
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

#include "MathEngine.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <unordered_set>
#include <random>

namespace tnsr {

// --- AutoGrad: The Backward Pass ---
// Performs a topological sort of the computational graph and applies the chain rule
// by calling `backward_op` on each tensor in reverse topological order.
void Tensor::backward() {
    std::vector<std::shared_ptr<TensorImpl>> topo;
    std::unordered_set<TensorImpl*> visited;
    
    std::function<void(std::shared_ptr<TensorImpl>)> build_topo = [&](std::shared_ptr<TensorImpl> v) {
        if (visited.find(v.get()) == visited.end()) {
            visited.insert(v.get());
            for (auto& child : v->parents) {
                build_topo(child);
            }
            topo.push_back(v);
        }
    };
    
    build_topo(impl);
    
    impl->ensure_grad();
    std::fill(impl->grad.begin(), impl->grad.end(), 1.0);
    
    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        if ((*it)->backward_op) {
            for (auto& parent : (*it)->parents) {
                parent->ensure_grad();
            }
            (*it)->backward_op();
        }
    }
}

namespace {

// Shared implementation for element-wise addition (sign = +1.0) and subtraction (sign = -1.0)
// with broadcasting across exact shapes, row vectors, column vectors, and scalars.
Tensor applyElementwiseAddSub(const std::shared_ptr<TensorImpl>& a, const std::shared_ptr<TensorImpl>& b, double sign) {
    const size_t a_rows = a->rows();
    const size_t a_cols = a->cols();
    const size_t b_rows = b->rows();
    const size_t b_cols = b->cols();

    if (a_rows == b_rows && a_cols == b_cols) {
        Tensor out(a_rows, a_cols);
        double* o_data = out.impl->data.data();
        const double* a_data = a->data.data();
        const double* b_data = b->data.data();
        const size_t n = a->data.size();
        for (size_t i = 0; i < n; ++i) {
            o_data[i] = a_data[i] + sign * b_data[i];
        }
        auto o = out.impl;
        o->parents = {a, b};
        o->backward_op = [a, b, o_ptr = o.get(), sign]() {
            const double* og = o_ptr->grad.data();
            double* ag = a->grad.data();
            double* bg = b->grad.data();
            const size_t len = o_ptr->grad.size();
            for (size_t i = 0; i < len; ++i) {
                ag[i] += og[i];
                bg[i] += sign * og[i];
            }
        };
        return out;
    }

    if (a_cols == b_cols && b_rows == 1) {
        Tensor out(a_rows, a_cols);
        for (size_t r = 0; r < a_rows; ++r) {
            for (size_t c = 0; c < a_cols; ++c) {
                out.impl->data[r * a_cols + c] = a->data[r * a_cols + c] + sign * b->data[c];
            }
        }
        auto o = out.impl;
        o->parents = {a, b};
        o->backward_op = [a, b, o_ptr = o.get(), sign]() {
            const size_t rows = o_ptr->rows();
            const size_t cols = o_ptr->cols();
            for (size_t r = 0; r < rows; ++r) {
                for (size_t c = 0; c < cols; ++c) {
                    double g = o_ptr->grad[r * cols + c];
                    a->grad[r * cols + c] += g;
                    b->grad[c] += sign * g;
                }
            }
        };
        return out;
    }

    if (a_rows == b_rows && b_cols == 1) {
        Tensor out(a_rows, a_cols);
        for (size_t r = 0; r < a_rows; ++r) {
            double b_val = sign * b->data[r];
            for (size_t c = 0; c < a_cols; ++c) {
                out.impl->data[r * a_cols + c] = a->data[r * a_cols + c] + b_val;
            }
        }
        auto o = out.impl;
        o->parents = {a, b};
        o->backward_op = [a, b, o_ptr = o.get(), sign]() {
            const size_t rows = o_ptr->rows();
            const size_t cols = o_ptr->cols();
            for (size_t r = 0; r < rows; ++r) {
                double sum_g = 0.0;
                for (size_t c = 0; c < cols; ++c) {
                    double g = o_ptr->grad[r * cols + c];
                    a->grad[r * cols + c] += g;
                    sum_g += g;
                }
                b->grad[r] += sign * sum_g;
            }
        };
        return out;
    }

    if (b_rows == 1 && b_cols == 1) {
        Tensor out(a_rows, a_cols);
        const double scalar = sign * b->data[0];
        for (size_t i = 0; i < a->data.size(); ++i) {
            out.impl->data[i] = a->data[i] + scalar;
        }
        auto o = out.impl;
        o->parents = {a, b};
        o->backward_op = [a, b, o_ptr = o.get(), sign]() {
            double sum_g = 0.0;
            for (size_t i = 0; i < o_ptr->grad.size(); ++i) {
                double g = o_ptr->grad[i];
                a->grad[i] += g;
                sum_g += g;
            }
            b->grad[0] += sign * sum_g;
        };
        return out;
    }

    if (a_rows == 1 && a_cols == 1) {
        Tensor out(b_rows, b_cols);
        const double scalar = a->data[0];
        for (size_t i = 0; i < b->data.size(); ++i) {
            out.impl->data[i] = scalar + sign * b->data[i];
        }
        auto o = out.impl;
        o->parents = {a, b};
        o->backward_op = [a, b, o_ptr = o.get(), sign]() {
            double sum_g = 0.0;
            for (size_t i = 0; i < o_ptr->grad.size(); ++i) {
                double g = o_ptr->grad[i];
                sum_g += g;
                b->grad[i] += sign * g;
            }
            a->grad[0] += sum_g;
        };
        return out;
    }

    if (b_cols == a_cols && a_rows == 1) {
        Tensor out(b_rows, b_cols);
        for (size_t r = 0; r < b_rows; ++r) {
            for (size_t c = 0; c < b_cols; ++c) {
                out.impl->data[r * b_cols + c] = a->data[c] + sign * b->data[r * b_cols + c];
            }
        }
        auto o = out.impl;
        o->parents = {a, b};
        o->backward_op = [a, b, o_ptr = o.get(), sign]() {
            const size_t rows = o_ptr->rows();
            const size_t cols = o_ptr->cols();
            for (size_t r = 0; r < rows; ++r) {
                for (size_t c = 0; c < cols; ++c) {
                    double g = o_ptr->grad[r * cols + c];
                    a->grad[c] += g;
                    b->grad[r * cols + c] += sign * g;
                }
            }
        };
        return out;
    }

    if (b_rows == a_rows && a_cols == 1) {
        Tensor out(b_rows, b_cols);
        for (size_t r = 0; r < b_rows; ++r) {
            double a_val = a->data[r];
            for (size_t c = 0; c < b_cols; ++c) {
                out.impl->data[r * b_cols + c] = a_val + sign * b->data[r * b_cols + c];
            }
        }
        auto o = out.impl;
        o->parents = {a, b};
        o->backward_op = [a, b, o_ptr = o.get(), sign]() {
            const size_t rows = o_ptr->rows();
            const size_t cols = o_ptr->cols();
            for (size_t r = 0; r < rows; ++r) {
                double sum_g = 0.0;
                for (size_t c = 0; c < cols; ++c) {
                    double g = o_ptr->grad[r * cols + c];
                    sum_g += g;
                    b->grad[r * cols + c] += sign * g;
                }
                a->grad[r] += sum_g;
            }
        };
        return out;
    }

    throw std::invalid_argument(
        sign > 0.0
            ? "Dimensions must match or be broadcastable for addition"
            : "Dimensions must match or be broadcastable for subtraction");
}

} // namespace

// --- Operator Overloading & Broadcasting ---
Tensor Tensor::operator+(const Tensor& other) const {
    return applyElementwiseAddSub(impl, other.impl, 1.0);
}

Tensor Tensor::operator-(const Tensor& other) const {
    return applyElementwiseAddSub(impl, other.impl, -1.0);
}

Tensor Tensor::operator*(const Tensor& other) const {
    if (impl->rows() != other.impl->rows() || impl->cols() != other.impl->cols()) {
        throw std::invalid_argument("Dimensions must match for element-wise multiplication");
    }
    Tensor out(impl->rows(), impl->cols());
    for (size_t i = 0; i < impl->data.size(); ++i) {
        out.impl->data[i] = impl->data[i] * other.impl->data[i];
    }
    
    auto a = impl;
    auto b = other.impl;
    auto o = out.impl;
    
    o->parents = {a, b};
    o->backward_op = [a, b, o_ptr = o.get()]() {
        for (size_t i = 0; i < o_ptr->grad.size(); ++i) {
            a->grad[i] += b->data[i] * o_ptr->grad[i];
            b->grad[i] += a->data[i] * o_ptr->grad[i];
        }
    };
    return out;
}

Tensor Tensor::operator*(double scalar) const {
    Tensor out(impl->rows(), impl->cols());
    for (size_t i = 0; i < impl->data.size(); ++i) {
        out.impl->data[i] = impl->data[i] * scalar;
    }
    
    auto a = impl;
    auto o = out.impl;
    
    o->parents = {a};
    o->backward_op = [a, o_ptr = o.get(), scalar]() {
        for (size_t i = 0; i < o_ptr->grad.size(); ++i) {
            a->grad[i] += scalar * o_ptr->grad[i];
        }
    };
    return out;
}

Tensor Tensor::operator/(const Tensor& other) const {
    auto a = impl;
    auto b = other.impl;

    if (b->rows() == 1 && b->cols() == 1) {
        Tensor out(a->rows(), a->cols());
        const double s = b->data[0];
        for (size_t i = 0; i < a->data.size(); ++i) {
            out.impl->data[i] = a->data[i] / s;
        }
        auto o = out.impl;
        o->parents = {a, b};
        o->backward_op = [a, b, o_ptr = o.get()]() {
            const double s_val = b->data[0];
            const double inv_s = 1.0 / s_val;
            const double inv_s2 = 1.0 / (s_val * s_val);
            double sum_b = 0.0;
            for (size_t i = 0; i < o_ptr->grad.size(); ++i) {
                double g = o_ptr->grad[i];
                a->grad[i] += g * inv_s;
                sum_b -= g * a->data[i] * inv_s2;
            }
            b->grad[0] += sum_b;
        };
        return out;
    }

    if (a->rows() == 1 && a->cols() == 1) {
        Tensor out(b->rows(), b->cols());
        const double s = a->data[0];
        for (size_t i = 0; i < b->data.size(); ++i) {
            out.impl->data[i] = s / b->data[i];
        }
        auto o = out.impl;
        o->parents = {a, b};
        o->backward_op = [a, b, o_ptr = o.get()]() {
            const double s_val = a->data[0];
            double sum_a = 0.0;
            for (size_t i = 0; i < o_ptr->grad.size(); ++i) {
                double g = o_ptr->grad[i];
                double bv = b->data[i];
                sum_a += g / bv;
                b->grad[i] -= g * s_val / (bv * bv);
            }
            a->grad[0] += sum_a;
        };
        return out;
    }

    if (a->rows() != b->rows() || a->cols() != b->cols()) {
        throw std::invalid_argument("Dimensions must match or be scalar for division");
    }

    Tensor out(a->rows(), a->cols());
    for (size_t i = 0; i < a->data.size(); ++i) {
        out.impl->data[i] = a->data[i] / b->data[i];
    }
    auto o = out.impl;
    o->parents = {a, b};
    o->backward_op = [a, b, o_ptr = o.get()]() {
        for (size_t i = 0; i < o_ptr->grad.size(); ++i) {
            double g = o_ptr->grad[i];
            double bv = b->data[i];
            a->grad[i] += g / bv;
            b->grad[i] -= g * a->data[i] / (bv * bv);
        }
    };
    return out;
}

Tensor Tensor::get_row(size_t index) const {
    if (index >= impl->rows()) {
        throw std::out_of_range("Row index out of bounds");
    }
    Tensor out(1, impl->cols());
    for (size_t c = 0; c < impl->cols(); ++c) {
        out.impl->data[c] = get(index, c);
    }
    
    auto a = impl;
    auto o = out.impl;
    
    o->parents = {a};
    o->backward_op = [a, o_ptr = o.get(), index]() {
        for (size_t c = 0; c < o_ptr->cols(); ++c) {
            a->grad[index * a->cols() + c] += o_ptr->grad[c];
        }
    };
    return out;
}

void Tensor::print(std::ostream& out) const {
    if (!impl) {
        out << "[null tensor]\n";
        return;
    }
    out << "[\n";
    for (size_t r = 0; r < impl->rows(); ++r) {
        out << "  [";
        for (size_t c = 0; c < impl->cols(); ++c) {
            out << std::setw(8) << std::setprecision(4) << std::fixed << get(r, c);
            if (c < impl->cols() - 1) out << ", ";
        }
        out << " ]\n";
    }
    out << "]\n";
}

void Tensor::print_grad(std::ostream& out) const {
    if (!impl) {
        out << "[null tensor]\n";
        return;
    }
    out << "[\n";
    for (size_t r = 0; r < impl->rows(); ++r) {
        out << "  [";
        for (size_t c = 0; c < impl->cols(); ++c) {
            out << std::setw(8) << std::setprecision(4) << std::fixed << get_grad(r, c);
            if (c < impl->cols() - 1) out << ", ";
        }
        out << " ]\n";
    }
    out << "]\n";
}

// --- Native Math Operations ---
// These functions are injected into the language as Native Functions.
// Implemented directly in standard C++ without external dependencies.

Tensor DotProduct(const Tensor& a, const Tensor& b) {
    if (a.cols() != b.rows()) {
        throw std::runtime_error("Matrix dimensions must agree for DotProduct");
    }
    
    const size_t M = a.rows();
    const size_t K = a.cols();
    const size_t N = b.cols();

    Tensor out(M, N);
    const double* a_data = a.impl->data.data();
    const double* b_data = b.impl->data.data();
    double* o_data = out.impl->data.data();

    for (size_t i = 0; i < M; ++i) {
        for (size_t k = 0; k < K; ++k) {
            const double a_val = a_data[i * K + k];
            for (size_t j = 0; j < N; ++j) {
                o_data[i * N + j] += a_val * b_data[k * N + j];
            }
        }
    }
    
    auto a_impl = a.impl;
    auto b_impl = b.impl;
    auto o_impl = out.impl;
    
    o_impl->parents = {a_impl, b_impl};
    o_impl->backward_op = [a_impl, b_impl, o_ptr = o_impl.get()]() {
        const size_t rows_a = a_impl->rows();
        const size_t cols_a = a_impl->cols();
        const size_t cols_b = b_impl->cols();
        const double* og = o_ptr->grad.data();
        const double* ad = a_impl->data.data();
        const double* bd = b_impl->data.data();
        double* ag = a_impl->grad.data();
        double* bg = b_impl->grad.data();

        // i -> k -> j loop ensures sequential memory access across cols_b for both bd and bg
        for (size_t i = 0; i < rows_a; ++i) {
            for (size_t k = 0; k < cols_a; ++k) {
                const double a_ik = ad[i * cols_a + k];
                double acc_a = 0.0;
                for (size_t j = 0; j < cols_b; ++j) {
                    const double g_ij = og[i * cols_b + j];
                    acc_a += g_ij * bd[k * cols_b + j];
                    bg[k * cols_b + j] += a_ik * g_ij;
                }
                ag[i * cols_a + k] += acc_a;
            }
        }
    };
    
    return out;
}

Tensor ReLU(const Tensor& a) {
    Tensor out(a.impl->rows(), a.impl->cols());
    for (size_t i = 0; i < a.impl->data.size(); ++i) {
        out.impl->data[i] = std::max(0.0, a.impl->data[i]);
    }
    
    auto a_impl = a.impl;
    auto o_impl = out.impl;
    
    o_impl->parents = {a_impl};
    o_impl->backward_op = [a_impl, o_ptr = o_impl.get()]() {
        for (size_t i = 0; i < o_ptr->grad.size(); ++i) {
            a_impl->grad[i] += (a_impl->data[i] > 0 ? 1.0 : 0.0) * o_ptr->grad[i];
        }
    };
    return out;
}

Tensor Sigmoid(const Tensor& a) {
    Tensor out(a.impl->rows(), a.impl->cols());
    for (size_t i = 0; i < a.impl->data.size(); ++i) {
        out.impl->data[i] = 1.0 / (1.0 + std::exp(-a.impl->data[i]));
    }
    
    auto a_impl = a.impl;
    auto o_impl = out.impl;
    
    o_impl->parents = {a_impl};
    o_impl->backward_op = [a_impl, o_ptr = o_impl.get()]() {
        for (size_t i = 0; i < o_ptr->grad.size(); ++i) {
            double s = o_ptr->data[i];
            a_impl->grad[i] += s * (1.0 - s) * o_ptr->grad[i];
        }
    };
    return out;
}

Tensor Softmax(const Tensor& a) {
    Tensor out(a.impl->rows(), a.impl->cols());
    for (size_t r = 0; r < a.impl->rows(); ++r) {
        double max_val = a.get(r, 0);
        for (size_t c = 1; c < a.impl->cols(); ++c) {
            max_val = std::max(max_val, a.get(r, c));
        }
        double sum = 0.0;
        for (size_t c = 0; c < a.impl->cols(); ++c) {
            double e = std::exp(a.get(r, c) - max_val);
            out.set(r, c, e);
            sum += e;
        }
        for (size_t c = 0; c < a.impl->cols(); ++c) {
            out.set(r, c, out.get(r, c) / sum);
        }
    }
    
    auto a_impl = a.impl;
    auto o_impl = out.impl;
    
    o_impl->parents = {a_impl};
    o_impl->backward_op = [a_impl, o_ptr = o_impl.get()]() {
        for (size_t r = 0; r < o_ptr->rows(); ++r) {
            for (size_t i = 0; i < o_ptr->cols(); ++i) {
                double out_i = o_ptr->data[r * o_ptr->cols() + i];
                for (size_t j = 0; j < o_ptr->cols(); ++j) {
                    double out_j = o_ptr->data[r * o_ptr->cols() + j];
                    double grad_j = o_ptr->grad[r * o_ptr->cols() + j];
                    if (i == j) {
                        a_impl->grad[r * a_impl->cols() + i] += out_i * (1.0 - out_i) * grad_j;
                    } else {
                        a_impl->grad[r * a_impl->cols() + i] += -out_j * out_i * grad_j;
                    }
                }
            }
        }
    };
    return out;
}

Tensor Transpose(const Tensor& a) {
    Tensor out(a.impl->cols(), a.impl->rows());
    for (size_t i = 0; i < a.impl->rows(); ++i) {
        for (size_t j = 0; j < a.impl->cols(); ++j) {
            out.set(j, i, a.get(i, j));
        }
    }
    
    auto a_impl = a.impl;
    auto o_impl = out.impl;
    o_impl->parents = {a_impl};
    o_impl->backward_op = [a_impl, o_ptr = o_impl.get()]() {
        for (size_t i = 0; i < a_impl->rows(); ++i) {
            for (size_t j = 0; j < a_impl->cols(); ++j) {
                a_impl->grad[i * a_impl->cols() + j] += o_ptr->grad[j * o_ptr->cols() + i];
            }
        }
    };
    return out;
}

void SaveTensor(const Tensor& t, const std::string& filename) {
    std::ofstream file(filename);
    if (!file) throw std::runtime_error("Could not open file for saving");
    file << t.impl->rows() << " " << t.impl->cols() << "\n";
    for (double val : t.impl->data) {
        file << val << " ";
    }
}

Tensor LoadTensor(const std::string& filename) {
    std::ifstream file(filename);
    if (!file) throw std::runtime_error("Could not open file for loading");
    size_t r, c;
    file >> r >> c;
    std::vector<double> vals(r * c);
    for (size_t i = 0; i < r * c; ++i) {
        file >> vals[i];
    }
    return Tensor(r, c, vals);
}

Tensor LoadCSV(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open CSV file: " + filename);
    }
    
    std::vector<double> values;
    std::string line;
    size_t rows = 0;
    size_t cols = 0;
    
    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string cell;
        size_t current_cols = 0;
        
        while (std::getline(ss, cell, ',')) {
            // Trim whitespace
            cell.erase(0, cell.find_first_not_of(" \t\r\n"));
            cell.erase(cell.find_last_not_of(" \t\r\n") + 1);
            if (!cell.empty()) {
                values.push_back(std::stod(cell));
                current_cols++;
            }
        }
        
        if (current_cols > 0) {
            if (rows == 0) cols = current_cols;
            else if (current_cols != cols) throw std::runtime_error("CSV rows have inconsistent column counts");
            rows++;
        }
    }
    
    return Tensor(rows, cols, values);
}


Tensor Slice(const Tensor& a, size_t row_start, size_t row_end, size_t col_start, size_t col_end) {
    if (row_start >= row_end || col_start >= col_end || row_end > a.rows() || col_end > a.cols()) {
        throw std::runtime_error("Invalid slice dimensions");
    }
    size_t new_rows = row_end - row_start;
    size_t new_cols = col_end - col_start;
    Tensor out(new_rows, new_cols);
    for (size_t r = 0; r < new_rows; ++r) {
        for (size_t c = 0; c < new_cols; ++c) {
            out.set(r, c, a.get(row_start + r, col_start + c));
        }
    }

    auto a_impl = a.impl;
    auto o_impl = out.impl;
    o_impl->parents = {a_impl};
    o_impl->backward_op = [a_impl, o_ptr = o_impl.get(), row_start, col_start, new_rows, new_cols]() {
        const size_t a_cols = a_impl->cols();
        for (size_t r = 0; r < new_rows; ++r) {
            for (size_t c = 0; c < new_cols; ++c) {
                a_impl->grad[(row_start + r) * a_cols + (col_start + c)] += o_ptr->grad[r * new_cols + c];
            }
        }
    };
    return out;
}

Tensor Concat(const std::vector<Tensor>& tensors, size_t axis) {
    if (tensors.size() < 2) {
        throw std::runtime_error("Concat expects at least 2 tensors");
    }

    if (axis == 1) {
        const size_t rows = tensors[0].rows();
        size_t total_cols = 0;
        std::vector<std::shared_ptr<TensorImpl>> parents_vec;
        parents_vec.reserve(tensors.size());

        for (const auto& t : tensors) {
            if (t.rows() != rows) {
                throw std::runtime_error("All tensors in column Concat (axis=1) must have the same number of rows");
            }
            total_cols += t.cols();
            parents_vec.push_back(t.impl);
        }

        Tensor out(rows, total_cols);
        size_t col_offset = 0;
        for (const auto& t : tensors) {
            const size_t t_cols = t.cols();
            for (size_t r = 0; r < rows; ++r) {
                for (size_t c = 0; c < t_cols; ++c) {
                    out.impl->data[r * total_cols + col_offset + c] = t.impl->data[r * t_cols + c];
                }
            }
            col_offset += t_cols;
        }

        auto o_impl = out.impl;
        o_impl->parents = parents_vec;
        o_impl->backward_op = [parents_vec, o_ptr = o_impl.get(), rows, total_cols]() {
            size_t c_off = 0;
            for (const auto& p : parents_vec) {
                const size_t p_cols = p->cols();
                for (size_t r = 0; r < rows; ++r) {
                    for (size_t c = 0; c < p_cols; ++c) {
                        p->grad[r * p_cols + c] += o_ptr->grad[r * total_cols + c_off + c];
                    }
                }
                c_off += p_cols;
            }
        };
        return out;
    }

    if (axis == 0) {
        const size_t cols = tensors[0].cols();
        size_t total_rows = 0;
        std::vector<std::shared_ptr<TensorImpl>> parents_vec;
        parents_vec.reserve(tensors.size());

        for (const auto& t : tensors) {
            if (t.cols() != cols) {
                throw std::runtime_error("All tensors in row ConcatRows (axis=0) must have the same number of columns");
            }
            total_rows += t.rows();
            parents_vec.push_back(t.impl);
        }

        Tensor out(total_rows, cols);
        size_t row_offset = 0;
        for (const auto& t : tensors) {
            const size_t t_rows = t.rows();
            for (size_t r = 0; r < t_rows; ++r) {
                for (size_t c = 0; c < cols; ++c) {
                    out.impl->data[(row_offset + r) * cols + c] = t.impl->data[r * cols + c];
                }
            }
            row_offset += t_rows;
        }

        auto o_impl = out.impl;
        o_impl->parents = parents_vec;
        o_impl->backward_op = [parents_vec, o_ptr = o_impl.get(), cols]() {
            size_t r_off = 0;
            for (const auto& p : parents_vec) {
                const size_t p_rows = p->rows();
                for (size_t r = 0; r < p_rows; ++r) {
                    for (size_t c = 0; c < cols; ++c) {
                        p->grad[r * cols + c] += o_ptr->grad[(r_off + r) * cols + c];
                    }
                }
                r_off += p_rows;
            }
        };
        return out;
    }

    throw std::runtime_error("Concat axis must be 0 (rows) or 1 (columns)");
}

Tensor OneHot(const Tensor& labels, size_t num_classes) {
    size_t N = labels.rows() > labels.cols() ? labels.rows() : labels.cols();
    Tensor out(N, num_classes);
    for (size_t i = 0; i < N; ++i) {
        int label = (int)labels.get(labels.rows() > labels.cols() ? i : 0, labels.cols() > labels.rows() ? i : 0);
        if (label >= 0 && static_cast<size_t>(label) < num_classes) {
            out.set(i, label, 1.0);
        }
    }
    return out;
}

Tensor CrossEntropyLoss(const Tensor& logits, const Tensor& targets) {
    if (logits.rows() != targets.rows() || logits.cols() != targets.cols()) {
        throw std::runtime_error("Logits and targets must have same dimensions for CrossEntropyLoss");
    }
    
    size_t N = logits.rows();
    size_t C = logits.cols();
    
    Tensor probs(N, C);
    double total_loss = 0.0;
    
    for (size_t i = 0; i < N; ++i) {
        double max_val = logits.get(i, 0);
        for (size_t j = 1; j < C; ++j) {
            if (logits.get(i, j) > max_val) max_val = logits.get(i, j);
        }
        
        double sum_exp = 0.0;
        for (size_t j = 0; j < C; ++j) {
            double e = std::exp(logits.get(i, j) - max_val);
            probs.set(i, j, e);
            sum_exp += e;
        }
        
        for (size_t j = 0; j < C; ++j) {
            double p = probs.get(i, j) / sum_exp;
            probs.set(i, j, p);
            if (targets.get(i, j) == 1.0) {
                total_loss += -std::log(p + 1e-9);
            }
        }
    }
    
    Tensor loss_tensor(1, 1);
    loss_tensor.set(0, 0, total_loss / N);
    
    auto logits_impl = logits.impl;
    auto loss_impl = loss_tensor.impl;
    
    loss_impl->parents = {logits_impl};
    loss_impl->backward_op = [logits_impl, probs, targets, N, C, loss_ptr = loss_impl.get()]() {
        double upstream_grad = loss_ptr->grad[0];
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < C; ++j) {
                double diff = probs.get(i, j) - targets.get(i, j);
                logits_impl->grad[i * C + j] += upstream_grad * diff / N;
            }
        }
    };
    
    return loss_tensor;
}

Tensor RandomMatrix(size_t rows, size_t cols) {
    static std::random_device rd;
    static std::mt19937 gen(rd());
    std::normal_distribution<double> d(0.0, 0.1);
    
    std::vector<double> vals(rows * cols);
    for (size_t i = 0; i < vals.size(); ++i) {
        vals[i] = d(gen);
    }
    return Tensor(rows, cols, vals);
}

Tensor RandUniform(size_t rows, size_t cols) {
    static std::random_device rd;
    static std::mt19937 gen(rd());
    std::uniform_real_distribution<double> d(0.0, 1.0);

    std::vector<double> vals(rows * cols);
    for (size_t i = 0; i < vals.size(); ++i) {
        vals[i] = d(gen);
    }
    return Tensor(rows, cols, vals);
}

Tensor AdamStep(Tensor w, double lr, double beta1, double beta2, double eps) {
    if (!w.impl) return w;
    const size_t n = w.impl->data.size();
    if (!w.impl->grad.empty()) {
        if (w.impl->adam_m.size() != n) {
            w.impl->adam_m.assign(n, 0.0);
            w.impl->adam_v.assign(n, 0.0);
            w.impl->adam_t = 0;
        }
        w.impl->adam_t++;
        const double bc1 = 1.0 - std::pow(beta1, static_cast<double>(w.impl->adam_t));
        const double bc2 = 1.0 - std::pow(beta2, static_cast<double>(w.impl->adam_t));

        double* data = w.impl->data.data();
        double* grad = w.impl->grad.data();
        double* m = w.impl->adam_m.data();
        double* v = w.impl->adam_v.data();

        for (size_t i = 0; i < n; ++i) {
            const double g = grad[i];
            m[i] = beta1 * m[i] + (1.0 - beta1) * g;
            v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g);
            const double m_hat = m[i] / bc1;
            const double v_hat = v[i] / bc2;
            data[i] -= lr * m_hat / (std::sqrt(v_hat) + eps);
            grad[i] = 0.0;
        }
    }
    w.impl->parents.clear();
    w.impl->backward_op = nullptr;
    return w;
}

// --- Neural Network Debugger Primitives Implementation ---

TensorHealthReport CheckHealth(const Tensor& t) {
    TensorHealthReport report;
    if (!t.impl) return report;

    report.rows = t.rows();
    report.cols = t.cols();
    report.total_elements = t.impl->data.size();
    if (report.total_elements == 0) return report;

    double sum = 0.0;
    double sum_sq = 0.0;
    report.min_val = t.impl->data[0];
    report.max_val = t.impl->data[0];

    for (double v : t.impl->data) {
        if (std::isnan(v)) {
            report.nan_count++;
        } else if (std::isinf(v)) {
            report.inf_count++;
        } else {
            if (v < report.min_val) report.min_val = v;
            if (v > report.max_val) report.max_val = v;
            sum += v;
            sum_sq += v * v;
            if (v <= 0.0) report.zero_count++;
        }
    }

    size_t valid_count = report.total_elements - report.nan_count - report.inf_count;
    if (valid_count > 0) {
        report.mean_val = sum / valid_count;
        double variance = (sum_sq / valid_count) - (report.mean_val * report.mean_val);
        report.std_val = variance > 0.0 ? std::sqrt(variance) : 0.0;
    }

    if (!t.impl->grad.empty()) {
        report.has_grad = true;
        double grad_sum_sq = 0.0;
        report.grad_min = t.impl->grad[0];
        report.grad_max = t.impl->grad[0];
        for (double g : t.impl->grad) {
            if (std::isnan(g)) {
                report.grad_nan_count++;
            } else if (std::isinf(g)) {
                report.grad_inf_count++;
            } else {
                if (g < report.grad_min) report.grad_min = g;
                if (g > report.grad_max) report.grad_max = g;
                grad_sum_sq += g * g;
            }
        }
        report.grad_norm = std::sqrt(grad_sum_sq);
    }

    return report;
}

void PrintHealthReport(const Tensor& t, const std::string& label, std::ostream& out) {
    TensorHealthReport r = CheckHealth(t);
    out << "============================================================\n";
    out << " [NN DEBUGGER REPORT] " << label << " (" << r.rows << " x " << r.cols << ")\n";
    out << "------------------------------------------------------------\n";
    if (r.nan_count > 0 || r.inf_count > 0) {
        out << "  [ANOMALY DETECTED] NaN elements: " << r.nan_count 
            << " | Inf elements: " << r.inf_count << "\n";
    }
    out << "  Data Stats:  Min: " << std::fixed << std::setprecision(4) << r.min_val
        << " | Max: " << r.max_val
        << " | Mean: " << r.mean_val
        << " | Std: " << r.std_val << "\n";
    
    double zero_pct = (r.total_elements > 0) ? (100.0 * r.zero_count / r.total_elements) : 0.0;
    out << "  Zero/Negative Activations: " << std::fixed << std::setprecision(1) << zero_pct << "%";
    if (zero_pct > 60.0) {
        out << "  [WARNING: Potential Dying Neurons]";
    }
    out << "\n";

    if (r.has_grad) {
        out << "  Gradient:    Norm: " << std::scientific << std::setprecision(4) << r.grad_norm
            << " | Min: " << r.grad_min << " | Max: " << r.grad_max;
        if (r.grad_nan_count > 0 || r.grad_inf_count > 0) {
            out << "  [ANOMALY: NaN/Inf in Gradients!]";
        } else if (r.grad_norm > 1000.0) {
            out << "  [WARNING: Exploding Gradients]";
        } else if (r.grad_norm > 0.0 && r.grad_norm < 1e-7) {
            out << "  [WARNING: Vanishing Gradients]";
        }
        out << "\n";
    }

    out << "  Status:      ";
    if (!r.is_healthy()) {
        out << "[CRITICAL: Numerical corruption detected]\n";
    } else if (zero_pct > 80.0) {
        out << "[WARNING: Severe neuron starvation / dead activations]\n";
    } else {
        out << "[OK: Tensor is numerically healthy]\n";
    }
    out << "============================================================\n" << std::defaultfloat;
}

bool AssertHealthy(const Tensor& t, const std::string& label) {
    TensorHealthReport r = CheckHealth(t);
    if (!r.is_healthy()) {
        std::string err = "[NN DEBUGGER ASSERTION FAILED] " + label + " contains ";
        if (r.nan_count > 0) err += std::to_string(r.nan_count) + " NaN elements. ";
        if (r.inf_count > 0) err += std::to_string(r.inf_count) + " Inf elements. ";
        if (r.grad_nan_count > 0) err += std::to_string(r.grad_nan_count) + " NaN gradients. ";
        if (r.grad_inf_count > 0) err += std::to_string(r.grad_inf_count) + " Inf gradients. ";
        throw std::runtime_error(err);
    }
    return true;
}

double ComputeGradNorm(const Tensor& t) {
    return CheckHealth(t).grad_norm;
}

double ComputeDeadRatio(const Tensor& t) {
    if (!t.impl || t.impl->data.empty()) return 0.0;
    size_t count = 0;
    for (double v : t.impl->data) {
        if (v <= 0.0) count++;
    }
    return (double)count / t.impl->data.size();
}

Tensor ClipGradNorm(const Tensor& t, double max_norm) {
    if (!t.impl || t.impl->grad.empty() || max_norm <= 0.0) return t;
    double norm = ComputeGradNorm(t);
    if (norm > max_norm && norm > 0.0) {
        double scale = max_norm / norm;
        for (double& g : t.impl->grad) {
            g *= scale;
        }
    }
    return t;
}

} // namespace tnsr
