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

#ifndef OPENCV_DNN_DETAIL_LAYERS_CONVOLUTION_HPP
#define OPENCV_DNN_DETAIL_LAYERS_CONVOLUTION_HPP

#include <opencv2/dnn/detail/layers_common.hpp>

namespace cv {
namespace dnn {
CV__DNN_INLINE_NS_BEGIN
//! @addtogroup dnnLayerList
//! @{



    class CV_EXPORTS BaseConvolutionLayer : public Layer
    {
    public:
        CV_DEPRECATED_EXTERNAL Size kernel, stride, pad, dilation, adjustPad;
        std::vector<size_t> adjust_pads;
        std::vector<size_t> kernel_size, strides, dilations;
        std::vector<size_t> pads_begin, pads_end;
        String padMode;
        int numOutput;
    };

    class CV_EXPORTS ConvolutionLayer : public BaseConvolutionLayer
    {
    public:
        static Ptr<BaseConvolutionLayer> create(const LayerParams& params);
        bool fusedActivation = false;
        bool fusedAdd = false;
        bool useWinograd = true; // Flag whether to use Winograd to speed up 3x3 convolution.
    };

    class CV_EXPORTS ConvolutionLayerInt8 : public BaseConvolutionLayer
    {
    public:
        int input_zp, output_zp;
        float input_sc, output_sc;

        // quantization type flag. The perChannel default is true, that means it contains the parameters
        // of per-Channel quantization. Otherwise, that means this layer contains per-Tensor quantized parameters.
        bool per_channel;
        bool useWinograd = false; // Flag whether to use Winograd to speed up 3x3 convolution.
        static Ptr<BaseConvolutionLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS DeconvolutionLayer : public BaseConvolutionLayer
    {
    public:
        static Ptr<BaseConvolutionLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS Conv2Layer : public Layer
    {
    public:
        static Ptr<Conv2Layer> create(const LayerParams& params);
        virtual void setWeights(InputArray weights, InputArray bias,
                                int C0, int accuracy) = 0;
        virtual bool fuseAddBias(InputArray bias) = 0;

        std::vector<int> strides, dilations, pads;
        int ngroups;
        AutoPadding auto_pad;
        bool ceil_mode;
    };

    class CV_EXPORTS Conv2Int8Layer : public Layer
    {
    public:
        static Ptr<Conv2Int8Layer> create(const LayerParams& params);
        static Ptr<Conv2Int8Layer> create(const Conv2Int8Params& params);

        int input_zp, output_zp;
        float input_sc, output_sc;
        bool per_channel;
        bool float_input = false;
        bool int32_output = false; // ONNX ConvInteger: int32 sums, zero points are inputs

        std::vector<int> strides, dilations, pads;
        int ngroups;
        AutoPadding auto_pad;
        bool ceil_mode;
    };

    class CV_EXPORTS ConvTranspose2Layer : public Layer
    {
    public:
        static Ptr<ConvTranspose2Layer> create(const LayerParams& params);
        virtual void setWeights(InputArray weights, InputArray bias,
                                int C0, int accuracy) = 0;
        virtual bool fuseAddBias(InputArray bias) = 0;

        std::vector<int> strides, dilations, pads, adjust_pads;
        int ngroups;
        AutoPadding auto_pad;
    };

    class CV_EXPORTS DeformConvLayer : public Layer
    {
    public:
        static Ptr<DeformConvLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS MaxUnpoolLayer : public Layer
    {
    public:
        Size poolKernel;
        Size poolPad;
        Size poolStride;

        static Ptr<MaxUnpoolLayer> create(const LayerParams &params);
    };

    class CV_EXPORTS Col2ImLayer : public Layer
    {
    public:
        static Ptr<Col2ImLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS CausalConvWithStateLayer : public Layer {
     public:
        static Ptr<CausalConvWithStateLayer> create(const LayerParams &params);
    };

//! @}
CV__DNN_INLINE_NS_END
}
}

#endif
