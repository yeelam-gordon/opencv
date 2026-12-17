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

#ifndef OPENCV_DNN_DETAIL_LAYERS_QUANTIZATION_HPP
#define OPENCV_DNN_DETAIL_LAYERS_QUANTIZATION_HPP

#include <opencv2/dnn/detail/layers_common.hpp>
#include <opencv2/dnn/detail/layers_arithmetic.hpp>
#include <opencv2/dnn/detail/layers_normalization.hpp>

namespace cv {
namespace dnn {
CV__DNN_INLINE_NS_BEGIN
//! @addtogroup dnnLayerList
//! @{



    class CV_EXPORTS QuantizeLayer : public Layer
    {
    public:
        std::vector<float> scales;
        std::vector<int> zeropoints;
        static Ptr<QuantizeLayer> create(const LayerParams &params);
    };

    class CV_EXPORTS QuantizeLinearLayer : public Layer
    {
    public:
        int axis;
        int block_size;
        int output_dtype;
        int output_onnx_dtype;  // raw ONNX dtype; disambiguates E5M2 vs E5M2FNUZ
        bool saturate;

        static Ptr<QuantizeLinearLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS DynamicQuantizeLinearLayer : public Layer
    {
    public:
        static Ptr<DynamicQuantizeLinearLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS DequantizeLayer : public Layer
    {
    public:
        std::vector<float> scales;
        std::vector<int> zeropoints;
        static Ptr<DequantizeLayer> create(const LayerParams &params);
    };

    class CV_EXPORTS DequantizeLinearLayer : public Layer
    {
    public:
        int axis;
        int block_size;

        static Ptr<DequantizeLinearLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS RequantizeLayer : public Layer
    {
    public:
        float scale, shift;
        static Ptr<RequantizeLayer> create(const LayerParams &params);
    };

    class CV_EXPORTS ActivationLayerInt8 : public ActivationLayer
    {
    public:
        int input_zp, output_zp;
        float input_sc, output_sc;
        Mat activationLUT;

        static Ptr<ActivationLayerInt8> create(const LayerParams &params);
        static Ptr<ActivationLayerInt8> create(const ActivationInt8Params &params);
    };

    class CV_EXPORTS EltwiseLayerInt8 : public Layer
    {
    public:
        std::vector<float> coeffs;
        std::vector<int> zeropoints;
        std::vector<float> scales;
        float output_sc;
        int output_zp;
        float offset;

        static Ptr<EltwiseLayerInt8> create(const LayerParams &params);
    };

    class CV_EXPORTS Eltwise2Int8Layer : public Layer
    {
    public:
        static Ptr<Eltwise2Int8Layer> create(const LayerParams& params);
        static Ptr<Eltwise2Int8Layer> create(const Eltwise2Int8Params& params);

        std::vector<float> scales;
        std::vector<int> zeropoints;
        float output_sc;
        int output_zp;
    };

    class CV_EXPORTS BatchNormLayerInt8 : public BatchNormLayer
    {
    public:
        float input_sc, output_sc;
        int input_zp, output_zp;
        static Ptr<BatchNormLayerInt8> create(const LayerParams &params);
    };

    class CV_EXPORTS ScaleLayerInt8 : public ScaleLayer
    {
    public:
        float output_sc;
        int output_zp;
        static Ptr<ScaleLayerInt8> create(const LayerParams &params);
    };

    class CV_EXPORTS ShiftLayerInt8 : public Layer
    {
    public:
        static Ptr<Layer> create(const LayerParams& params);
    };

//! @}
CV__DNN_INLINE_NS_END
}
}

#endif
