/*
 * =====================================================================================
 *
 *       Filename:  AST.h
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

#include "Lexer.h"
#include <memory>
#include <vector>
#include <string>

namespace tnsr {

class ASTVisitor;

/**
 * @brief Base class for all Abstract Syntax Tree (AST) nodes.
 */
class ASTNode {
public:
    virtual ~ASTNode() = default;
    virtual void accept(ASTVisitor& visitor) = 0;
};

/**
 * @brief Base class for expressions (nodes that evaluate to a value).
 */
class Expr : public ASTNode {};

class NumberExpr : public Expr {
public:
    double value;
    NumberExpr(double val) : value(val) {}
    void accept(ASTVisitor& visitor) override;
};

class StringExpr : public Expr {
public:
    std::string value;
    StringExpr(const std::string& val) : value(val) {}
    void accept(ASTVisitor& visitor) override;
};

class VariableExpr : public Expr {
public:
    std::string name;
    VariableExpr(const std::string& name) : name(name) {}
    void accept(ASTVisitor& visitor) override;
};

class VectorExpr : public Expr {
public:
    std::vector<double> values;
    VectorExpr(const std::vector<double>& values) : values(values) {}
    void accept(ASTVisitor& visitor) override;
};

class MatrixExpr : public Expr {
public:
    size_t rows;
    size_t cols;
    std::vector<double> values;
    MatrixExpr(size_t r, size_t c, const std::vector<double>& vals) : rows(r), cols(c), values(vals) {}
    void accept(ASTVisitor& visitor) override;
};


class CallExpr : public Expr {
public:
    std::string callee;
    std::vector<std::unique_ptr<Expr>> arguments;
    CallExpr(const std::string& callee, std::vector<std::unique_ptr<Expr>> args) : callee(callee), arguments(std::move(args)) {}
    void accept(ASTVisitor& visitor) override;
};

class LoadExpr : public Expr {
public:
    std::string filename;
    LoadExpr(const std::string& filename) : filename(filename) {}
    void accept(ASTVisitor& visitor) override;
};


class LoadCSVExpr : public Expr {
public:
    std::string filename;
    LoadCSVExpr(const std::string& filename) : filename(filename) {}
    void accept(ASTVisitor& visitor) override;
};

class PropertyGetExpr : public Expr {
public:
    std::unique_ptr<Expr> object;
    std::string name;
    PropertyGetExpr(std::unique_ptr<Expr> obj, const std::string& name) : object(std::move(obj)), name(name) {}
    void accept(ASTVisitor& visitor) override;
};

class IndexExpr : public Expr {
public:
    std::unique_ptr<Expr> object;
    std::unique_ptr<Expr> index;
    IndexExpr(std::unique_ptr<Expr> obj, std::unique_ptr<Expr> idx) : object(std::move(obj)), index(std::move(idx)) {}
    void accept(ASTVisitor& visitor) override;
};

class UnaryExpr : public Expr {
public:
    TokenType op;
    std::unique_ptr<Expr> right;
    UnaryExpr(TokenType op, std::unique_ptr<Expr> r) : op(op), right(std::move(r)) {}
    void accept(ASTVisitor& visitor) override;
};

class BinaryExpr : public Expr {
public:
    std::unique_ptr<Expr> left;
    TokenType op;
    std::unique_ptr<Expr> right;
    BinaryExpr(std::unique_ptr<Expr> l, TokenType op, std::unique_ptr<Expr> r) : left(std::move(l)), op(op), right(std::move(r)) {}
    void accept(ASTVisitor& visitor) override;
};

class Stmt : public ASTNode {};

class ExprStmt : public Stmt {
public:
    std::unique_ptr<Expr> expr;
    ExprStmt(std::unique_ptr<Expr> e) : expr(std::move(e)) {}
    void accept(ASTVisitor& visitor) override;
};

class LetStmt : public Stmt {
public:
    std::string name;
    std::unique_ptr<Expr> initializer;
    LetStmt(const std::string& name, std::unique_ptr<Expr> init) : name(name), initializer(std::move(init)) {}
    void accept(ASTVisitor& visitor) override;
};

class AssignStmt : public Stmt {
public:
    std::string name;
    std::unique_ptr<Expr> value;
    AssignStmt(const std::string& name, std::unique_ptr<Expr> val) : name(name), value(std::move(val)) {}
    void accept(ASTVisitor& visitor) override;
};

class PrintStmt : public Stmt {
public:
    std::vector<std::unique_ptr<Expr>> args;
    
    PrintStmt(std::vector<std::unique_ptr<Expr>> a) : args(std::move(a)) {}
    void accept(ASTVisitor& visitor) override;
};

class ForStmt : public Stmt {
public:
    std::string loopVar;
    int startVal;
    int endVal;
    std::vector<std::unique_ptr<Stmt>> body;
    
    ForStmt(const std::string& var, int start, int end, std::vector<std::unique_ptr<Stmt>> body)
        : loopVar(var), startVal(start), endVal(end), body(std::move(body)) {}
    void accept(ASTVisitor& visitor) override;
};

class WhileStmt : public Stmt {
public:
    std::unique_ptr<Expr> condition;
    std::vector<std::unique_ptr<Stmt>> body;
    
    WhileStmt(std::unique_ptr<Expr> condition, std::vector<std::unique_ptr<Stmt>> body)
        : condition(std::move(condition)), body(std::move(body)) {}
    void accept(ASTVisitor& visitor) override;
};

class IfStmt : public Stmt {
public:
    std::unique_ptr<Expr> condition;
    std::vector<std::unique_ptr<Stmt>> thenBranch;
    std::vector<std::unique_ptr<Stmt>> elseBranch;
    
    IfStmt(std::unique_ptr<Expr> condition, std::vector<std::unique_ptr<Stmt>> thenBranch, std::vector<std::unique_ptr<Stmt>> elseBranch)
        : condition(std::move(condition)), thenBranch(std::move(thenBranch)), elseBranch(std::move(elseBranch)) {}
    void accept(ASTVisitor& visitor) override;
};

class FunctionStmt : public Stmt {
public:
    std::string name;
    std::vector<std::string> params;
    std::vector<std::unique_ptr<Stmt>> body;
    
    FunctionStmt(const std::string& name, const std::vector<std::string>& params, std::vector<std::unique_ptr<Stmt>> body)
        : name(name), params(params), body(std::move(body)) {}
    void accept(ASTVisitor& visitor) override;
};

class ReturnStmt : public Stmt {
public:
    std::unique_ptr<Expr> value;
    ReturnStmt(std::unique_ptr<Expr> value) : value(std::move(value)) {}
    void accept(ASTVisitor& visitor) override;
};

class SaveStmt : public Stmt {
public:
    std::unique_ptr<Expr> expr;
    std::string filename;
    SaveStmt(std::unique_ptr<Expr> expr, const std::string& filename) : expr(std::move(expr)), filename(filename) {}
    void accept(ASTVisitor& visitor) override;
};

class BackwardStmt : public Stmt {
public:
    std::unique_ptr<Expr> expr;
    BackwardStmt(std::unique_ptr<Expr> expr) : expr(std::move(expr)) {}
    void accept(ASTVisitor& visitor) override;
};

/**
 * @brief The ASTVisitor interface implements the Visitor design pattern.
 * It allows us to separate operations (like Printing or Evaluating) from the AST nodes themselves.
 */
class ASTVisitor {
public:
    virtual ~ASTVisitor() = default;
    virtual void visit(NumberExpr& expr) = 0;
    virtual void visit(StringExpr& expr) = 0;
    virtual void visit(VariableExpr& expr) = 0;
    virtual void visit(VectorExpr& expr) = 0;
    virtual void visit(MatrixExpr& expr) = 0;
    virtual void visit(CallExpr& expr) = 0;
    virtual void visit(LoadExpr& expr) = 0;
    virtual void visit(LoadCSVExpr& expr) = 0;
    virtual void visit(PropertyGetExpr& expr) = 0;
    virtual void visit(IndexExpr& expr) = 0;
    virtual void visit(UnaryExpr& expr) = 0;
    virtual void visit(BinaryExpr& expr) = 0;
    virtual void visit(ExprStmt& stmt) = 0;
    virtual void visit(LetStmt& stmt) = 0;
    virtual void visit(AssignStmt& stmt) = 0;
    virtual void visit(PrintStmt& stmt) = 0;
    virtual void visit(ForStmt& stmt) = 0;
    virtual void visit(WhileStmt& stmt) = 0;
    virtual void visit(IfStmt& stmt) = 0;
    virtual void visit(FunctionStmt& stmt) = 0;
    virtual void visit(ReturnStmt& stmt) = 0;
    virtual void visit(SaveStmt& stmt) = 0;
    virtual void visit(BackwardStmt& stmt) = 0;
};

} // namespace tnsr
