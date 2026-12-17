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

#ifndef OPENCV_DNN_DETAIL_LAYERS_COMMON_HPP
#define OPENCV_DNN_DETAIL_LAYERS_COMMON_HPP

#include <opencv2/dnn.hpp>

namespace cv {
namespace dnn {
CV__DNN_INLINE_NS_BEGIN
//! @addtogroup dnnLayerList
//! @{



    enum AutoPadding
    {
        AUTO_PAD_NONE = 0,
        AUTO_PAD_SAME_UPPER = 1,
        AUTO_PAD_SAME_LOWER = 2,
        AUTO_PAD_VALID = 3
    };


    struct Conv2Int8Params
    {
        String name;
        std::vector<int> strides, dilations, pads;
        int ngroups = 1;
        AutoPadding auto_pad = AUTO_PAD_NONE;
        bool ceil_mode = false;
        float input_sc = 1.f;
        int input_zp = 0;
        float output_sc = 1.f;
        int output_zp = 0;
        bool per_channel = true;
        bool input_is_u8 = false;
        bool float_input = false; // accept FP32 NCHW and quantize+interleave internally
        // blobs[0] = quantized weights, blobs[1] = fused bias, blobs[2] = output multiplier
        Mat weights, bias, outputMultiplier;
    };


    struct Pool2Int8Params
    {
        String name;
        std::vector<int> kernel_shape, strides, dilations, pads;
        AutoPadding auto_pad = AUTO_PAD_NONE;
        bool ceil_mode = false;
        bool is_global_pooling = false;
        bool is_max_pool = true;
        bool count_include_pad = false;
        float input_sc = 1.f;
        int input_zp = 0;
        float output_sc = 1.f;
        int output_zp = 0;
    };


    struct InnerProductInt8Params
    {
        String name;
        int axis = 1;
        int num_output = 0;
        float input_sc = 1.f;
        int input_zp = 0;
        float output_sc = 1.f;
        int output_zp = 0;
        int output_type = CV_8S;
        bool per_channel = true;
        // blobs[0] = weights, blobs[1] = bias, blobs[2] = output multiplier
        Mat weights, bias, outputMultiplier;
    };


    // Forward declaration for computational Graph used by If/Loop layers
    class Graph;


    /* Activation function pointer type.
       Used for fast, platform-optimized activation implementations.
       @param input  pointer to input data
       @param output pointer to output data (can be same as input for in-place)
       @param len    number of elements
       @param params activation-specific parameters (e.g., alpha, beta)
    */
    typedef void (*ActivationFunc)(const void* input, void* output,
                                   size_t len, const float* params);

    /** Activation type enumeration for dispatched activation function retrieval. */
    enum ActivationType {
        ACTIV_NONE = 0,
        ACTIV_MISH,
        ACTIV_SWISH,
        ACTIV_SIGMOID,
        ACTIV_TANH,
        ACTIV_ELU,
        ACTIV_HARDSWISH,
        ACTIV_HARDSIGMOID,
        ACTIV_GELU,
        ACTIV_GELU_APPROX,
        ACTIV_RELU,
        ACTIV_CLIP,
        ACTIV_LOG,
        ACTIV_ERF,
        ACTIV_EXP,
        ACTIV_SIN,
        ACTIV_COS,
        ACTIV_SINH,
        ACTIV_COSH,
        ACTIV_TAN,
        ACTIV_SOFTPLUS,
        ACTIV_BNLL,
        ACTIV_ASINH,
        ACTIV_ACOSH,
        ACTIV_ATANH
    };

    /** Returns a platform-optimized activation function pointer for the given type.
        The returned function is selected via CPU dispatch for the best available ISA. */
    CV_EXPORTS ActivationFunc getActivationFunc(int activationType);


    /* Activations */
    class CV_EXPORTS ActivationLayer : public Layer
    {
    public:
        virtual int getLayouts(const std::vector<DataLayout>& actualInputs,
                                std::vector<DataLayout>& desiredInputs,
                                const int requiredOutputs,
                                std::vector<DataLayout>& outputs) const CV_OVERRIDE;
        virtual void forwardSlice(const float* /*src*/, float* /*dst*/, int /*len*/,
                                  size_t /*outPlaneSize*/, int /*cn0*/, int /*cn1*/) const {}
        virtual void forwardSlice(const int* /*src*/, const int* /*lut*/, int* /*dst*/, int /*len*/,
                                  size_t /*outPlaneSize*/, int /*cn0*/, int /*cn1*/) const {}
        virtual void forwardSlice(const int8_t* /*src*/, const int8_t* /*lut*/, int8_t* /*dst*/, int /*len*/,
                                  size_t /*outPlaneSize*/, int /*cn0*/, int /*cn1*/) const {}

        /** Returns a platform-optimized activation function pointer for this layer.
            @return function pointer, or nullptr if not available for the given depth
        */
        virtual ActivationFunc getActivationFunc(int /*depth*/,
                                                 std::vector<float>& /*activParams*/) const
        { return nullptr; }
    };

    struct ActivationInt8Params
    {
        String name;
        String activationType; // "ReLUInt8", "SigmoidInt8", etc.
        float input_sc = 1.f;
        int input_zp = 0;
        float output_sc = 1.f;
        int output_zp = 0;
        Mat activationLUT;
    };


    struct Eltwise2Int8Params
    {
        String name;
        std::vector<float> input_scales;
        std::vector<int> input_zeropoints;
        float output_sc = 1.f;
        int output_zp = 0;
        bool with_relu = false;
        String operation = "add";
    };


    // Shared reduction enum for DNN loss layers
    enum LossReduction
    {
        LOSS_REDUCTION_NONE = 0,
        LOSS_REDUCTION_MEAN = 1,
        LOSS_REDUCTION_SUM = 2
    };


    struct MatMulInt8Params
    {
        String name;
        int num_output = 0;
        int inp_dims = 2;
        float input_sc = 1.f;
        int input_zp = 0;
        float output_sc = 1.f;
        int output_zp = 0;
        int output_type = CV_8S;
        bool per_channel = true;
        Mat weights, bias, outputMultiplier;
    };

//! @}
CV__DNN_INLINE_NS_END
}
}

#endif
