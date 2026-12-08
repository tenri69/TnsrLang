/*
 * =====================================================================================
 *
 *       Filename:  Evaluator.cpp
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

#include "Evaluator.h"
#include <stdexcept>
#include <iostream>
#include <cmath>
#include <limits>

namespace tnsr {

// The Evaluator executes the AST. It walks the tree (Tree-Walk Interpreter) and 
// evaluates each node. It also manages variables and scope via the Environment.

Evaluator::Evaluator(std::ostream& out) : out(out), environment(&globalEnv), lastValue(0, 0) {
    // --- Standard Library (Native Functions) ---
    // Here we inject C++ functions into the TnsrLang global environment.
    // This allows the scripting language to call fast C++ code natively.
    globalEnv.defineNative("MSELoss", [](const std::vector<Tensor>& args) {
        if (args.size() != 2) throw std::runtime_error("MSELoss expects 2 arguments");
        Tensor pred = args[0];
        Tensor target = args[1];
        Tensor error = pred - target;
        Tensor loss = DotProduct(Transpose(error), error);
        return loss * (1.0 / (pred.impl->rows() * pred.impl->cols()));
    });

    globalEnv.defineNative("CrossEntropyLoss", [](const std::vector<Tensor>& args) {
        if (args.size() != 2) throw std::runtime_error("CrossEntropyLoss expects 2 arguments: (logits, targets)");
        return CrossEntropyLoss(args[0], args[1]);
    });

    globalEnv.defineNative("Slice", [](const std::vector<Tensor>& args) {
        if (args.size() != 5) throw std::runtime_error("Slice expects 5 arguments: (tensor, r_start, r_end, c_start, c_end)");
        return Slice(args[0], (size_t)args[1].get(0,0), (size_t)args[2].get(0,0), (size_t)args[3].get(0,0), (size_t)args[4].get(0,0));
    });

    globalEnv.defineNative("OneHot", [](const std::vector<Tensor>& args) {
        if (args.size() != 2) throw std::runtime_error("OneHot expects 2 arguments: (labels, num_classes)");
        return OneHot(args[0], (size_t)args[1].get(0,0));
    });

    globalEnv.defineNative("SGD_Step", [](const std::vector<Tensor>& args) {
        if (args.size() != 2) throw std::runtime_error("SGD_Step expects 2 arguments: (weights, learning_rate)");
        Tensor w = args[0];
        double lr = args[1].get(0, 0);
        if (!w.impl->grad.empty()) {
            double* data = w.impl->data.data();
            double* grad = w.impl->grad.data();
            const size_t n = w.impl->data.size();
            for (size_t i = 0; i < n; ++i) {
                data[i] -= grad[i] * lr;
                grad[i] = 0.0;
            }
        }
        w.impl->parents.clear();
        w.impl->backward_op = nullptr;
        return w;
    });

    globalEnv.defineNative("DotProduct", [](const std::vector<Tensor>& args) {
        if (args.size() != 2) throw std::runtime_error("DotProduct expects 2 arguments");
        return DotProduct(args[0], args[1]);
    });

    globalEnv.defineNative("Sigmoid", [](const std::vector<Tensor>& args) {
        if (args.size() != 1) throw std::runtime_error("Sigmoid expects 1 argument");
        return Sigmoid(args[0]);
    });

    globalEnv.defineNative("ReLU", [](const std::vector<Tensor>& args) {
        if (args.size() != 1) throw std::runtime_error("ReLU expects 1 argument");
        return ReLU(args[0]);
    });

    globalEnv.defineNative("Transpose", [](const std::vector<Tensor>& args) {
        if (args.size() != 1) throw std::runtime_error("Transpose expects 1 argument");
        return Transpose(args[0]);
    });

    globalEnv.defineNative("Softmax", [](const std::vector<Tensor>& args) {
        if (args.size() != 1) throw std::runtime_error("Softmax expects 1 argument");
        return Softmax(args[0]);
    });

    globalEnv.defineNative("RandomMatrix", [](const std::vector<Tensor>& args) {
        if (args.size() != 2) throw std::runtime_error("RandomMatrix expects 2 arguments (rows, cols)");
        return RandomMatrix((size_t)args[0].get(0, 0), (size_t)args[1].get(0, 0));
    });

    globalEnv.defineNative("RandUniform", [](const std::vector<Tensor>& args) {
        if (args.size() != 2) throw std::runtime_error("RandUniform expects 2 arguments (rows, cols)");
        return RandUniform((size_t)args[0].get(0, 0), (size_t)args[1].get(0, 0));
    });

    globalEnv.defineNative("Concat", [](const std::vector<Tensor>& args) {
        if (args.size() < 2) throw std::runtime_error("Concat expects at least 2 tensor arguments");
        return Concat(args, 1);
    });

    globalEnv.defineNative("ConcatRows", [](const std::vector<Tensor>& args) {
        if (args.size() < 2) throw std::runtime_error("ConcatRows expects at least 2 tensor arguments");
        return Concat(args, 0);
    });

    globalEnv.defineNative("Adam_Step", [](const std::vector<Tensor>& args) {
        if (args.size() < 2) throw std::runtime_error("Adam_Step expects at least 2 arguments: (weights, learning_rate)");
        double lr = args[1].get(0, 0);
        double beta1 = args.size() >= 3 ? args[2].get(0, 0) : 0.9;
        double beta2 = args.size() >= 4 ? args[3].get(0, 0) : 0.999;
        double eps = args.size() >= 5 ? args[4].get(0, 0) : 1e-8;
        return AdamStep(args[0], lr, beta1, beta2, eps);
    });

    globalEnv.defineNative("ZeroGrad", [](const std::vector<Tensor>& args) {
        if (args.size() != 1) throw std::runtime_error("ZeroGrad expects 1 argument");
        Tensor w = args[0];
        if (!w.impl->grad.empty()) {
            std::fill(w.impl->grad.begin(), w.impl->grad.end(), 0.0);
        }
        return w;
    });

    // --- Neural Network Debugger Primitives ---
    globalEnv.defineNative("Diagnose", [this](const std::vector<Tensor>& args) {
        if (args.empty()) throw std::runtime_error("Diagnose expects at least 1 tensor argument");
        std::string label = "Tensor";
        if (args.size() >= 2 && args[1].impl && args[1].impl->is_string) {
            label = args[1].impl->label;
        }
        PrintHealthReport(args[0], label, this->out);
        return args[0];
    });

    globalEnv.defineNative("AssertHealthy", [](const std::vector<Tensor>& args) {
        if (args.empty()) throw std::runtime_error("AssertHealthy expects at least 1 tensor argument");
        std::string label = "Tensor";
        if (args.size() >= 2 && args[1].impl && args[1].impl->is_string) {
            label = args[1].impl->label;
        }
        AssertHealthy(args[0], label);
        return args[0];
    });

    globalEnv.defineNative("GradNorm", [](const std::vector<Tensor>& args) {
        if (args.size() != 1) throw std::runtime_error("GradNorm expects 1 argument");
        return Tensor(1, 1, {ComputeGradNorm(args[0])});
    });

    globalEnv.defineNative("DeadRatio", [](const std::vector<Tensor>& args) {
        if (args.size() != 1) throw std::runtime_error("DeadRatio expects 1 argument");
        return Tensor(1, 1, {ComputeDeadRatio(args[0])});
    });

    globalEnv.defineNative("ClipGradNorm", [](const std::vector<Tensor>& args) {
        if (args.size() != 2) throw std::runtime_error("ClipGradNorm expects 2 arguments: (tensor, max_norm)");
        double max_norm = args[1].get(0, 0);
        return ClipGradNorm(args[0], max_norm);
    });
}

void Evaluator::setDebugNN(bool enable) {
    debugNN = enable;
    if (enable) {
        globalEnv.defineNative("CorruptTensorNaN", [](const std::vector<Tensor>& args) {
            if (args.empty()) throw std::runtime_error("CorruptTensorNaN expects 1 argument");
            Tensor copy(args[0].rows(), args[0].cols(), args[0].impl->data);
            if (!copy.impl->data.empty()) {
                copy.impl->data[0] = std::numeric_limits<double>::quiet_NaN();
            }
            return copy;
        });
    }
}

void Evaluator::evaluate(const std::vector<std::unique_ptr<Stmt>>& statements) {
    for (const auto& stmt : statements) {
        evaluate(*stmt);
    }
}

void Evaluator::executeBlock(const std::vector<std::unique_ptr<Stmt>>& statements, Environment* env) {
    Environment* previous = this->environment;
    this->environment = env;
    try {
        for (const auto& stmt : statements) {
            evaluate(*stmt);
        }
    } catch (...) {
        this->environment = previous;
        throw;
    }
    this->environment = previous;
}

void Evaluator::evaluate(Stmt& stmt) {
    stmt.accept(*this);
}

Tensor Evaluator::evaluate(Expr& expr) {
    expr.accept(*this);
    return lastValue;
}

void Evaluator::visit(NumberExpr& expr) {
    lastValue = Tensor(1, 1, {expr.value});
}

void Evaluator::visit(StringExpr& expr) {
    lastValue = Tensor::FromString(expr.value);
}

void Evaluator::visit(VariableExpr& expr) {
    lastValue = environment->get(expr.name);
}

void Evaluator::visit(VectorExpr& expr) {
    lastValue = Tensor(expr.values.size(), 1, expr.values);
}

void Evaluator::visit(MatrixExpr& expr) {
    lastValue = Tensor(expr.rows, expr.cols, expr.values);
}






void Evaluator::visit(LoadExpr& expr) {
    lastValue = LoadTensor(expr.filename);
}

void Evaluator::visit(UnaryExpr& expr) {
    Tensor right = evaluate(*expr.right);
    if (expr.op == TokenType::MINUS) {
        lastValue = right * (-1.0);
    } else if (expr.op == TokenType::BANG) {
        lastValue = Tensor(1, 1, {right.get(0, 0) == 0.0 ? 1.0 : 0.0});
    } else {
        throw std::runtime_error("Unsupported unary operation");
    }
}

void Evaluator::visit(BinaryExpr& expr) {
    Tensor left = evaluate(*expr.left);
    Tensor right = evaluate(*expr.right);
    
    if (expr.op == TokenType::PLUS) {
        lastValue = left + right;
    } else if (expr.op == TokenType::MINUS) {
        lastValue = left - right;
    } else if (expr.op == TokenType::STAR) {
        if (left.impl->rows() == 1 && left.impl->cols() == 1) {
            lastValue = right * left.get(0, 0);
        } else if (right.impl->rows() == 1 && right.impl->cols() == 1) {
            lastValue = left * right.get(0, 0);
        } else {
            lastValue = left * right; // Element-wise multiplication
        }
    } else if (expr.op == TokenType::SLASH) {
        lastValue = left / right;
    } else if (expr.op == TokenType::PERCENT) {
        if (right.impl->rows() == 1 && right.impl->cols() == 1) {
            double denom = right.get(0, 0);
            Tensor res(left.rows(), left.cols());
            for (size_t i = 0; i < left.impl->data.size(); ++i) {
                res.impl->data[i] = std::fmod(left.impl->data[i], denom);
            }
            lastValue = res;
        } else if (left.rows() == right.rows() && left.cols() == right.cols()) {
            Tensor res(left.rows(), left.cols());
            for (size_t i = 0; i < left.impl->data.size(); ++i) {
                res.impl->data[i] = std::fmod(left.impl->data[i], right.impl->data[i]);
            }
            lastValue = res;
        } else {
            throw std::runtime_error("Dimensions must match or right operand must be scalar for '%'");
        }
    } else if (expr.op == TokenType::LESS) {
        lastValue = Tensor(1, 1, {left.get(0, 0) < right.get(0, 0) ? 1.0 : 0.0});
    } else if (expr.op == TokenType::LESS_EQUAL) {
        lastValue = Tensor(1, 1, {left.get(0, 0) <= right.get(0, 0) ? 1.0 : 0.0});
    } else if (expr.op == TokenType::GREATER) {
        lastValue = Tensor(1, 1, {left.get(0, 0) > right.get(0, 0) ? 1.0 : 0.0});
    } else if (expr.op == TokenType::GREATER_EQUAL) {
        lastValue = Tensor(1, 1, {left.get(0, 0) >= right.get(0, 0) ? 1.0 : 0.0});
    } else if (expr.op == TokenType::EQUAL_EQUAL) {
        if (left.impl->is_string && right.impl->is_string) {
            lastValue = Tensor(1, 1, {left.impl->label == right.impl->label ? 1.0 : 0.0});
        } else {
            bool eq = std::abs(left.get(0, 0) - right.get(0, 0)) <= 1e-12;
            lastValue = Tensor(1, 1, {eq ? 1.0 : 0.0});
        }
    } else if (expr.op == TokenType::BANG_EQUAL) {
        if (left.impl->is_string && right.impl->is_string) {
            lastValue = Tensor(1, 1, {left.impl->label != right.impl->label ? 1.0 : 0.0});
        } else {
            bool neq = std::abs(left.get(0, 0) - right.get(0, 0)) > 1e-12;
            lastValue = Tensor(1, 1, {neq ? 1.0 : 0.0});
        }
    } else {
        throw std::runtime_error("Unsupported binary operation");
    }
}

void Evaluator::visit(CallExpr& expr) {
    std::vector<Tensor> evaluatedArgs;
    for (const auto& arg : expr.arguments) {
        evaluatedArgs.push_back(evaluate(*arg));
    }

    if (environment->hasNative(expr.callee)) {
        lastValue = environment->getNative(expr.callee)(evaluatedArgs);
        return;
    }

    FunctionStmt* func = environment->getFunc(expr.callee);
    if (expr.arguments.size() != func->params.size()) {
        throw std::runtime_error("Expected " + std::to_string(func->params.size()) + " arguments but got " + std::to_string(expr.arguments.size()) + ".");
    }
    
    Environment localEnv(environment);
    for (size_t i = 0; i < evaluatedArgs.size(); ++i) {
        localEnv.define(func->params[i], evaluatedArgs[i]);
    }
    
    try {
        executeBlock(func->body, &localEnv);
    } catch (ReturnException& returnValue) {
        lastValue = returnValue.value;
        return;
    }
    lastValue = Tensor(1, 1, {0.0});
}


void Evaluator::visit(LoadCSVExpr& expr) {
    lastValue = LoadCSV(expr.filename);
}

void Evaluator::visit(PropertyGetExpr& expr) {
    Tensor obj = evaluate(*expr.object);
    if (expr.name == "grad") {
        if (obj.impl->grad.empty()) {
            lastValue = Tensor(obj.impl->rows(), obj.impl->cols());
        } else {
            lastValue = Tensor(obj.impl->rows(), obj.impl->cols(), obj.impl->grad);
        }
    } else {
        throw std::runtime_error("Unknown property: " + expr.name);
    }
}

void Evaluator::visit(IndexExpr& expr) {
    Tensor obj = evaluate(*expr.object);
    Tensor index = evaluate(*expr.index);
    lastValue = obj.get_row((size_t)index.get(0,0));
}

void Evaluator::visit(ExprStmt& stmt) {
    evaluate(*stmt.expr);
}

void Evaluator::visit(LetStmt& stmt) {
    Tensor value = evaluate(*stmt.initializer);
    if (debugNN && value.impl && !value.impl->is_string) {
        TensorHealthReport rep = CheckHealth(value);
        if (!rep.is_healthy()) {
            out << "[NN DEBUGGER ALERT] Variable '" << stmt.name << "' was initialized with NaN/Inf values!\n";
        }
    }
    environment->define(stmt.name, value);
}

void Evaluator::visit(AssignStmt& stmt) {
    Tensor value = evaluate(*stmt.value);
    if (debugNN && value.impl && !value.impl->is_string) {
        TensorHealthReport rep = CheckHealth(value);
        if (!rep.is_healthy()) {
            out << "[NN DEBUGGER ALERT] Variable '" << stmt.name << "' was assigned NaN/Inf values!\n";
        }
    }
    environment->assign(stmt.name, value);
}

void Evaluator::visit(PrintStmt& stmt) {
    if (stmt.args.empty()) {
        out << "\n";
        return;
    }
    if (stmt.args.size() == 1) {
        Tensor val = evaluate(*stmt.args[0]);
        if (val.impl && val.impl->is_string) {
            out << val.impl->label << "\n";
        } else {
            val.print(out);
        }
        return;
    }
    for (size_t i = 0; i < stmt.args.size(); ++i) {
        if (i > 0) out << " ";
        Tensor val = evaluate(*stmt.args[i]);
        if (!val.impl) {
            out << "[null]";
        } else if (val.impl->is_string) {
            out << val.impl->label;
        } else if (val.rows() == 1 && val.cols() == 1) {
            out << std::fixed << std::setprecision(4) << val.get(0, 0) << std::defaultfloat;
        } else {
            out << "\n";
            val.print(out);
        }
    }
    out << "\n";
}

void Evaluator::visit(ForStmt& stmt) {
    for (int i = stmt.startVal; i <= stmt.endVal; ++i) {
        Environment localEnv(environment);
        localEnv.define(stmt.loopVar, Tensor(1, 1, {(double)i}));
        executeBlock(stmt.body, &localEnv);
    }
}

void Evaluator::visit(WhileStmt& stmt) {
    while (evaluate(*stmt.condition).get(0, 0) != 0.0) {
        Environment localEnv(environment);
        executeBlock(stmt.body, &localEnv);
    }
}

void Evaluator::visit(IfStmt& stmt) {
    Tensor cond = evaluate(*stmt.condition);
    if (cond.get(0, 0) != 0.0) {
        Environment localEnv(environment);
        executeBlock(stmt.thenBranch, &localEnv);
    } else if (!stmt.elseBranch.empty()) {
        Environment localEnv(environment);
        executeBlock(stmt.elseBranch, &localEnv);
    }
}

void Evaluator::visit(FunctionStmt& stmt) {
    environment->defineFunc(stmt.name, &stmt);
}

void Evaluator::visit(ReturnStmt& stmt) {
    Tensor value = evaluate(*stmt.value);
    throw ReturnException(value);
}

void Evaluator::visit(SaveStmt& stmt) {
    Tensor t = evaluate(*stmt.expr);
    SaveTensor(t, stmt.filename);
}

void Evaluator::visit(BackwardStmt& stmt) {
    Tensor t = evaluate(*stmt.expr);
    t.backward();
    if (debugNN) {
        TensorHealthReport lossRep = CheckHealth(t);
        if (!lossRep.is_healthy()) {
            out << "[NN DEBUGGER ALERT] Loss tensor is corrupted with NaN/Inf during backward pass!\n";
        }
        for (const auto& pair : environment->values) {
            const std::string& name = pair.first;
            const Tensor& varTensor = pair.second;
            if (varTensor.impl && !varTensor.impl->grad.empty()) {
                double gnorm = ComputeGradNorm(varTensor);
                if (std::isnan(gnorm) || std::isinf(gnorm)) {
                    out << "[NN DEBUGGER ALERT] Gradient of '" << name << "' collapsed to NaN/Inf!\n";
                } else if (gnorm > 1000.0) {
                    out << "[NN DEBUGGER WARNING] Exploding gradient on '" << name << "' (Norm: " 
                        << std::scientific << std::setprecision(4) << gnorm << ")\n" << std::defaultfloat;
                } else if (gnorm > 0.0 && gnorm < 1e-7) {
                    out << "[NN DEBUGGER WARNING] Vanishing gradient on '" << name << "' (Norm: " 
                        << std::scientific << std::setprecision(4) << gnorm << ")\n" << std::defaultfloat;
                }
            }
        }
    }
}

} // namespace tnsr
