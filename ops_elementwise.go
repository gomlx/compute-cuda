// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package cudabackend

import (
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/pkg/errors"
)

func (f *Function) addUnaryOp(op compute.OpType, x compute.Value) (compute.Value, error) {
	if err := f.checkWritable(op.String()); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, op.String())
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.UnaryOp(op, xNode.shape)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: %s(%s)", BackendName, op, xNode.shape)
	}
	return f.addNode(&irNode{
		opType: op,
		shape:  outShape,
		inputs: []*irNode{xNode},
	}), nil
}

func (f *Function) addBinaryOp(op compute.OpType, lhs, rhs compute.Value) (compute.Value, error) {
	if err := f.checkWritable(op.String()); err != nil {
		return nil, err
	}
	lNode, err := f.unwrapNode(lhs, op.String()+"(lhs)")
	if err != nil {
		return nil, err
	}
	rNode, err := f.unwrapNode(rhs, op.String()+"(rhs)")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.BinaryOp(op, lNode.shape, rNode.shape)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: %s(%s, %s)", BackendName, op, lNode.shape, rNode.shape)
	}
	return f.addNode(&irNode{
		opType: op,
		shape:  outShape,
		inputs: []*irNode{lNode, rNode},
	}), nil
}

func (f *Function) addCmpOp(op compute.OpType, lhs, rhs compute.Value) (compute.Value, error) {
	if err := f.checkWritable(op.String()); err != nil {
		return nil, err
	}
	lNode, err := f.unwrapNode(lhs, op.String()+"(lhs)")
	if err != nil {
		return nil, err
	}
	rNode, err := f.unwrapNode(rhs, op.String()+"(rhs)")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.ComparisonOp(op, lNode.shape, rNode.shape)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: %s(%s, %s)", BackendName, op, lNode.shape, rNode.shape)
	}
	return f.addNode(&irNode{
		opType: op,
		shape:  outShape,
		inputs: []*irNode{lNode, rNode},
	}), nil
}

// --- Unary operations ---

func (f *Function) Abs(x compute.Value) (compute.Value, error)        { return f.addUnaryOp(compute.OpTypeAbs, x) }
func (f *Function) Ceil(x compute.Value) (compute.Value, error)       { return f.addUnaryOp(compute.OpTypeCeil, x) }
func (f *Function) Clz(x compute.Value) (compute.Value, error)        { return f.addUnaryOp(compute.OpTypeClz, x) }
func (f *Function) Cos(x compute.Value) (compute.Value, error)        { return f.addUnaryOp(compute.OpTypeCos, x) }
func (f *Function) Erf(x compute.Value) (compute.Value, error)        { return f.addUnaryOp(compute.OpTypeErf, x) }
func (f *Function) Exp(x compute.Value) (compute.Value, error)        { return f.addUnaryOp(compute.OpTypeExp, x) }
func (f *Function) Expm1(x compute.Value) (compute.Value, error)      { return f.addUnaryOp(compute.OpTypeExpm1, x) }
func (f *Function) Floor(x compute.Value) (compute.Value, error)      { return f.addUnaryOp(compute.OpTypeFloor, x) }
func (f *Function) Log(x compute.Value) (compute.Value, error)        { return f.addUnaryOp(compute.OpTypeLog, x) }
func (f *Function) Log1p(x compute.Value) (compute.Value, error)      { return f.addUnaryOp(compute.OpTypeLog1p, x) }
func (f *Function) Logistic(x compute.Value) (compute.Value, error)   { return f.addUnaryOp(compute.OpTypeLogistic, x) }
func (f *Function) Neg(x compute.Value) (compute.Value, error)        { return f.addUnaryOp(compute.OpTypeNeg, x) }
func (f *Function) Round(x compute.Value) (compute.Value, error)      { return f.addUnaryOp(compute.OpTypeRound, x) }
func (f *Function) Rsqrt(x compute.Value) (compute.Value, error)      { return f.addUnaryOp(compute.OpTypeRsqrt, x) }
func (f *Function) Sign(x compute.Value) (compute.Value, error)       { return f.addUnaryOp(compute.OpTypeSign, x) }
func (f *Function) Sin(x compute.Value) (compute.Value, error)        { return f.addUnaryOp(compute.OpTypeSin, x) }
func (f *Function) Sqrt(x compute.Value) (compute.Value, error)       { return f.addUnaryOp(compute.OpTypeSqrt, x) }
func (f *Function) Tanh(x compute.Value) (compute.Value, error)       { return f.addUnaryOp(compute.OpTypeTanh, x) }
func (f *Function) LogicalNot(x compute.Value) (compute.Value, error) { return f.addUnaryOp(compute.OpTypeLogicalNot, x) }
func (f *Function) BitwiseNot(x compute.Value) (compute.Value, error) { return f.addUnaryOp(compute.OpTypeBitwiseNot, x) }
func (f *Function) BitCount(x compute.Value) (compute.Value, error)   { return f.addUnaryOp(compute.OpTypeBitCount, x) }
func (f *Function) IsFinite(x compute.Value) (compute.Value, error) {
	return f.addPredUnaryOp(compute.OpTypeIsFinite, x)
}
func (f *Function) IsNaN(x compute.Value) (compute.Value, error) {
	return f.addPredUnaryOp(compute.OpTypeIsNaN, x)
}
func (f *Function) Conj(x compute.Value) (compute.Value, error) { return f.addUnaryOp(compute.OpTypeConj, x) }
func (f *Function) Real(x compute.Value) (compute.Value, error) {
	return f.addComplexPartOp(compute.OpTypeReal, x)
}
func (f *Function) Imag(x compute.Value) (compute.Value, error) {
	return f.addComplexPartOp(compute.OpTypeImag, x)
}

func (f *Function) addPredUnaryOp(op compute.OpType, x compute.Value) (compute.Value, error) {
	if err := f.checkWritable(op.String()); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, op.String())
	if err != nil {
		return nil, err
	}
	if !xNode.shape.DType.IsFloat() && !xNode.shape.DType.IsComplex() {
		return nil, errors.Errorf("backend %q: %s requires float or complex input, got %s", BackendName, op, xNode.shape)
	}
	outShape := xNode.shape.Clone()
	outShape.DType = dtypes.Bool
	return f.addNode(&irNode{
		opType: op,
		shape:  outShape,
		inputs: []*irNode{xNode},
	}), nil
}

func (f *Function) addComplexPartOp(op compute.OpType, x compute.Value) (compute.Value, error) {
	if err := f.checkWritable(op.String()); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, op.String())
	if err != nil {
		return nil, err
	}
	outShape := xNode.shape.Clone()
	switch xNode.shape.DType {
	case dtypes.Complex64:
		outShape.DType = dtypes.Float32
	case dtypes.Complex128:
		outShape.DType = dtypes.Float64
	default:
		return nil, errors.Errorf("backend %q: %s requires Complex64 or Complex128, got %s", BackendName, op, xNode.shape)
	}
	return f.addNode(&irNode{
		opType: op,
		shape:  outShape,
		inputs: []*irNode{xNode},
	}), nil
}

// --- Binary arithmetic, logical, bitwise, complex ---

func (f *Function) Add(lhs, rhs compute.Value) (compute.Value, error)        { return f.addBinaryOp(compute.OpTypeAdd, lhs, rhs) }
func (f *Function) Sub(lhs, rhs compute.Value) (compute.Value, error)        { return f.addBinaryOp(compute.OpTypeSub, lhs, rhs) }
func (f *Function) Mul(lhs, rhs compute.Value) (compute.Value, error)        { return f.addBinaryOp(compute.OpTypeMul, lhs, rhs) }
func (f *Function) Div(lhs, rhs compute.Value) (compute.Value, error)        { return f.addBinaryOp(compute.OpTypeDiv, lhs, rhs) }
func (f *Function) Rem(lhs, rhs compute.Value) (compute.Value, error)        { return f.addBinaryOp(compute.OpTypeRem, lhs, rhs) }
func (f *Function) Pow(lhs, rhs compute.Value) (compute.Value, error)        { return f.addBinaryOp(compute.OpTypePow, lhs, rhs) }
func (f *Function) Max(lhs, rhs compute.Value) (compute.Value, error)        { return f.addBinaryOp(compute.OpTypeMax, lhs, rhs) }
func (f *Function) Min(lhs, rhs compute.Value) (compute.Value, error)        { return f.addBinaryOp(compute.OpTypeMin, lhs, rhs) }
func (f *Function) Atan2(lhs, rhs compute.Value) (compute.Value, error)      { return f.addBinaryOp(compute.OpTypeAtan2, lhs, rhs) }
func (f *Function) LogicalAnd(lhs, rhs compute.Value) (compute.Value, error) { return f.addBinaryOp(compute.OpTypeLogicalAnd, lhs, rhs) }
func (f *Function) LogicalOr(lhs, rhs compute.Value) (compute.Value, error)  { return f.addBinaryOp(compute.OpTypeLogicalOr, lhs, rhs) }
func (f *Function) LogicalXor(lhs, rhs compute.Value) (compute.Value, error) { return f.addBinaryOp(compute.OpTypeLogicalXor, lhs, rhs) }
func (f *Function) BitwiseAnd(lhs, rhs compute.Value) (compute.Value, error) { return f.addBinaryOp(compute.OpTypeBitwiseAnd, lhs, rhs) }
func (f *Function) BitwiseOr(lhs, rhs compute.Value) (compute.Value, error)  { return f.addBinaryOp(compute.OpTypeBitwiseOr, lhs, rhs) }
func (f *Function) BitwiseXor(lhs, rhs compute.Value) (compute.Value, error) { return f.addBinaryOp(compute.OpTypeBitwiseXor, lhs, rhs) }
func (f *Function) ShiftLeft(lhs, rhs compute.Value) (compute.Value, error)  { return f.addBinaryOp(compute.OpTypeShiftLeft, lhs, rhs) }
func (f *Function) ShiftRightArithmetic(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addBinaryOp(compute.OpTypeShiftRightArithmetic, lhs, rhs)
}
func (f *Function) ShiftRightLogical(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addBinaryOp(compute.OpTypeShiftRightLogical, lhs, rhs)
}
func (f *Function) Complex(lhs, rhs compute.Value) (compute.Value, error) {
	if err := f.checkWritable("Complex"); err != nil {
		return nil, err
	}
	lNode, err := f.unwrapNode(lhs, "Complex(real)")
	if err != nil {
		return nil, err
	}
	rNode, err := f.unwrapNode(rhs, "Complex(imag)")
	if err != nil {
		return nil, err
	}
	var complexDT dtypes.DType
	switch lNode.shape.DType {
	case dtypes.Float32:
		complexDT = dtypes.Complex64
	case dtypes.Float64:
		complexDT = dtypes.Complex128
	default:
		return nil, errors.Errorf("backend %q: Complex requires Float32 or Float64, got %s", BackendName, lNode.shape)
	}
	bcastShape, err := shapeinference.BinaryOp(compute.OpTypeAdd, lNode.shape, rNode.shape)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Complex(%s, %s)", BackendName, lNode.shape, rNode.shape)
	}
	bcastShape.DType = complexDT
	return f.addNode(&irNode{
		opType: compute.OpTypeComplex,
		shape:  bcastShape,
		inputs: []*irNode{lNode, rNode},
	}), nil
}

// --- Comparisons ---

func (f *Function) Equal(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addCmpOp(compute.OpTypeEqual, lhs, rhs)
}
func (f *Function) NotEqual(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addCmpOp(compute.OpTypeNotEqual, lhs, rhs)
}
func (f *Function) GreaterThan(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addCmpOp(compute.OpTypeGreaterThan, lhs, rhs)
}
func (f *Function) GreaterOrEqual(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addCmpOp(compute.OpTypeGreaterOrEqual, lhs, rhs)
}
func (f *Function) LessThan(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addCmpOp(compute.OpTypeLessThan, lhs, rhs)
}
func (f *Function) LessOrEqual(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addCmpOp(compute.OpTypeLessOrEqual, lhs, rhs)
}
func (f *Function) EqualTotalOrder(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addCmpOp(compute.OpTypeEqualTotalOrder, lhs, rhs)
}
func (f *Function) NotEqualTotalOrder(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addCmpOp(compute.OpTypeNotEqualTotalOrder, lhs, rhs)
}
func (f *Function) GreaterThanTotalOrder(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addCmpOp(compute.OpTypeGreaterThanTotalOrder, lhs, rhs)
}
func (f *Function) GreaterOrEqualTotalOrder(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addCmpOp(compute.OpTypeGreaterOrEqualTotalOrder, lhs, rhs)
}
func (f *Function) LessThanTotalOrder(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addCmpOp(compute.OpTypeLessThanTotalOrder, lhs, rhs)
}
func (f *Function) LessOrEqualTotalOrder(lhs, rhs compute.Value) (compute.Value, error) {
	return f.addCmpOp(compute.OpTypeLessOrEqualTotalOrder, lhs, rhs)
}

// --- ConvertDType, Bitcast, Identity, Where, Clamp, Barriers ---

func (f *Function) ConvertDType(x compute.Value, dtype dtypes.DType) (compute.Value, error) {
	if err := f.checkWritable("ConvertDType"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, "ConvertDType")
	if err != nil {
		return nil, err
	}
	if !f.builder.backend.capabilities.DTypes[dtype] {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: ConvertDType target %s", BackendName, dtype)
	}
	outShape := xNode.shape.Clone()
	outShape.DType = dtype
	return f.addNode(&irNode{
		opType: compute.OpTypeConvertDType,
		shape:  outShape,
		inputs: []*irNode{xNode},
	}), nil
}

func (f *Function) Bitcast(x compute.Value, targetDType dtypes.DType) (compute.Value, error) {
	if err := f.checkWritable("Bitcast"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, "Bitcast")
	if err != nil {
		return nil, err
	}
	if !f.builder.backend.capabilities.DTypes[targetDType] && !targetDType.IsPacked() {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: Bitcast target %s", BackendName, targetDType)
	}
	outShape, err := shapeinference.Bitcast(xNode.shape, targetDType)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Bitcast(%s -> %s)", BackendName, xNode.shape, targetDType)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeBitcast,
		shape:  outShape,
		inputs: []*irNode{xNode},
	}), nil
}

func (f *Function) Identity(x compute.Value) (compute.Value, error) {
	if err := f.checkWritable("Identity"); err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, "Identity")
	if err != nil {
		return nil, err
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeIdentity,
		shape:  xNode.shape.Clone(),
		inputs: []*irNode{xNode},
	}), nil
}

func (f *Function) Where(condition, onTrue, onFalse compute.Value) (compute.Value, error) {
	if err := f.checkWritable("Where"); err != nil {
		return nil, err
	}
	cNode, err := f.unwrapNode(condition, "Where(condition)")
	if err != nil {
		return nil, err
	}
	tNode, err := f.unwrapNode(onTrue, "Where(onTrue)")
	if err != nil {
		return nil, err
	}
	fNode, err := f.unwrapNode(onFalse, "Where(onFalse)")
	if err != nil {
		return nil, err
	}
	outShape, err := shapeinference.Where(cNode.shape, tNode.shape, fNode.shape)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Where(%s, %s, %s)", BackendName, cNode.shape, tNode.shape, fNode.shape)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeWhere,
		shape:  outShape,
		inputs: []*irNode{cNode, tNode, fNode},
	}), nil
}

func (f *Function) Clamp(minVal, x, maxVal compute.Value) (compute.Value, error) {
	if err := f.checkWritable("Clamp"); err != nil {
		return nil, err
	}
	minNode, err := f.unwrapNode(minVal, "Clamp(min)")
	if err != nil {
		return nil, err
	}
	xNode, err := f.unwrapNode(x, "Clamp(x)")
	if err != nil {
		return nil, err
	}
	maxNode, err := f.unwrapNode(maxVal, "Clamp(max)")
	if err != nil {
		return nil, err
	}
	if minNode.shape.DType != xNode.shape.DType || maxNode.shape.DType != xNode.shape.DType {
		return nil, errors.Errorf("backend %q: Clamp dtype mismatch: min=%s, x=%s, max=%s",
			BackendName, minNode.shape.DType, xNode.shape.DType, maxNode.shape.DType)
	}
	if xNode.shape.DType.IsComplex() || xNode.shape.DType == dtypes.Bool {
		return nil, errors.Wrapf(compute.ErrNotImplemented, "backend %q: Clamp unsupported dtype %s", BackendName, xNode.shape.DType)
	}
	// Broadcast (min, x) then with max using standard BinaryOp shape inference.
	s01, err := shapeinference.BinaryOp(compute.OpTypeMin, minNode.shape, xNode.shape)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Clamp(min=%s, x=%s)", BackendName, minNode.shape, xNode.shape)
	}
	outShape, err := shapeinference.BinaryOp(compute.OpTypeMax, s01, maxNode.shape)
	if err != nil {
		return nil, errors.Wrapf(err, "backend %q: Clamp(x=%s, max=%s)", BackendName, xNode.shape, maxNode.shape)
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeClamp,
		shape:  outShape,
		inputs: []*irNode{minNode, xNode, maxNode},
	}), nil
}

func (f *Function) OptimizationBarrier(operands ...compute.Value) ([]compute.Value, error) {
	if err := f.checkWritable("OptimizationBarrier"); err != nil {
		return nil, err
	}
	outs := make([]compute.Value, len(operands))
	for i, op := range operands {
		n, err := f.unwrapNode(op, "OptimizationBarrier")
		if err != nil {
			return nil, err
		}
		outs[i] = f.addNode(&irNode{
			opType: compute.OpTypeOptimizationBarrier,
			shape:  n.shape.Clone(),
			inputs: []*irNode{n},
		})
	}
	return outs, nil
}

func (f *Function) SchedulingBarrier(operand compute.Value, dependencies ...compute.Value) (compute.Value, error) {
	if err := f.checkWritable("SchedulingBarrier"); err != nil {
		return nil, err
	}
	opNode, err := f.unwrapNode(operand, "SchedulingBarrier(operand)")
	if err != nil {
		return nil, err
	}
	inputs := make([]*irNode, 1+len(dependencies))
	inputs[0] = opNode
	for i, dep := range dependencies {
		dn, err := f.unwrapNode(dep, "SchedulingBarrier(dep)")
		if err != nil {
			return nil, err
		}
		inputs[1+i] = dn
	}
	return f.addNode(&irNode{
		opType: compute.OpTypeSchedulingBarrier,
		shape:  opNode.shape.Clone(),
		inputs: inputs,
	}), nil
}

// Helper to suppress unused import if shapes isn't referenced directly.
var _ = shapes.Invalid
