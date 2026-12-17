/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2013, OpenCV Foundation, all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#ifndef OPENCV_DNN_DETAIL_LAYERS_MATRIX_HPP
#define OPENCV_DNN_DETAIL_LAYERS_MATRIX_HPP

#include <opencv2/dnn/detail/layers_common.hpp>

namespace cv {
namespace dnn {
CV__DNN_INLINE_NS_BEGIN
//! @addtogroup dnnLayerList
//! @{



    /** @brief This function performs array summation based
    * on the Einstein summation convention. The function
    * allows for concise expressions of various mathematical
    * operations using subscripts.
    *
    * By default, the labels are placed in alphabetical
    * order at the end of the output.
    * For example:
    * if `c = einsum("i,j", a, b)`, then `c[i,j] == a[i]*b[j]`.
    * However, if `c = einsum("j,i", a, b)`, then `c[i,j] = a[j]*b[i]`.
    * Alternatively, you can control the output order or prevent
    * an axis from being summed/force an axis to be summed
    * by providing indices for the output.
    * For example:
    * `diag(a)`         -> `einsum("ii->i", a)`
    * `sum(a, axis=0)`  -> `einsum("i...->", a)`
    * Subscripts at the beginning and end may be specified
    * by putting an ellipsis "..." in the middle.
    * For instance, the function `einsum("i...i", a)` takes
    * the diagonal of the first and last dimensions of
    * the operand, and `einsum("ij...,jk...->ik...")` performs
    * the matrix product using the first two indices
    * of each operand instead of the last two.
    * When there is only one operand, no axes being summed,
    *  and no output parameter, this function returns
    * a view into the operand instead of creating a copy.
     */
    class CV_EXPORTS EinsumLayer : public Layer
    {
    public:
        static Ptr<EinsumLayer> create(const LayerParams& params);
    };

    /**
     * `InnerProduct`, `MatMul` and `Gemm` operations are all implemented by Fully Connected Layer.
     * Parameter `is_matmul` is used to distinguish `MatMul` and `Gemm` from `InnerProduct`.
     */
    class CV_EXPORTS InnerProductLayer : public Layer
    {
    public:
        int axis;
        static Ptr<InnerProductLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS InnerProductLayerInt8 : public InnerProductLayer
    {
    public:
        int input_zp, output_zp;
        float input_sc, output_sc;
        int output_type; // CV_8S or CV_8U

        // quantization type flag. The perChannel default is true, that means it contains the parameters
        // of per-Channel quantization. Otherwise, that means this layer contains per-Tensor quantized parameters.
        bool per_channel;
        static Ptr<InnerProductLayerInt8> create(const LayerParams& params);
        static Ptr<InnerProductLayerInt8> create(const InnerProductInt8Params& params);
    };

    class CV_EXPORTS DetLayer : public Layer
    {
    public:
        static Ptr<DetLayer> create(const LayerParams &params);
    };

    class CV_EXPORTS GemmLayer : public Layer {
    public:
        bool trans_a;
        bool trans_b;
        float alpha;
        float beta;
        bool flatten_a;

        static Ptr<GemmLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS MatMulLayer : public Layer {
     public:
        bool trans_a;
        bool trans_b;
        float alpha;
        float beta;

        static Ptr<MatMulLayer> create(const LayerParams &params);
    };

    // com.microsoft MatMulNBits: weights stay n-bit packed, dequantized per block during the GEMM
    class CV_EXPORTS MatMulNBitsLayer : public Layer {
     public:
        int K;
        int N;
        int bits;
        int block_size;

        static Ptr<MatMulNBitsLayer> create(const LayerParams &params);
    };

    class CV_EXPORTS MatMulInt8Layer : public MatMulLayer
    {
    public:
        int input_zp, output_zp;
        float input_sc, output_sc;
        int output_type;
        bool per_channel;
        //! ONNX MatMulInteger (opset 10) mode: int32 output, B and both zero points are inputs
        bool int32_output = false;

        /** @brief Creates the ONNX MatMulInteger form of the layer.
         * @param params layer parameters; "int32_output" must be true, because the requantizing
         *        int8 form is built only from MatMulInt8Params, by the QDQ fusion
         * @return the MatMulInteger layer: Y = (A - a_zero_point) * (B - b_zero_point) in int32
         */
        static Ptr<MatMulInt8Layer> create(const LayerParams& params);
        static Ptr<MatMulInt8Layer> create(const MatMulInt8Params& params);
    };

//! @}
CV__DNN_INLINE_NS_END
}
}

#endif
