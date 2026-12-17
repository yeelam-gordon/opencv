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

#ifndef OPENCV_DNN_DETAIL_LAYERS_POOLING_HPP
#define OPENCV_DNN_DETAIL_LAYERS_POOLING_HPP

#include <opencv2/dnn/detail/layers_common.hpp>

namespace cv {
namespace dnn {
CV__DNN_INLINE_NS_BEGIN
//! @addtogroup dnnLayerList
//! @{



    class CV_EXPORTS HardmaxLayer : public Layer
    {
    public:
        static Ptr<HardmaxLayer> create(const LayerParams& params);
    };


    /** @brief ArgMax/ArgMin layer
     * @note returns indices as floats, which means the supported range is [-2^24; 2^24]
     */
    class CV_EXPORTS ArgLayer : public Layer
    {
    public:
        static Ptr<ArgLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS PoolingLayer : public Layer
    {
    public:
        int type;
        std::vector<size_t> kernel_size, strides;
        std::vector<size_t> pads_begin, pads_end;
        bool globalPooling; //!< Flag is true if at least one of the axes is global pooled.
        std::vector<bool> isGlobalPooling;
        bool computeMaxIdx;
        String padMode;
        bool ceilMode;
        // If true for average pooling with padding, divide an every output region
        // by a whole kernel area. Otherwise exclude zero padded values and divide
        // by number of real values.
        bool avePoolPaddedArea;
        // ROIPooling parameters.
        Size pooledSize;
        float spatialScale;
        // PSROIPooling parameters.
        int psRoiOutChannels;

        static Ptr<PoolingLayer> create(const LayerParams& params);
    };

    // Old-engine int8 pooling. Created directly by the ONNX importer for
    // QLinearAveragePool / QLinearGlobalAveragePool / int8 MaxPool ops.
    // Inherits PoolingLayer so it can delegate to TIMVX / NGRAPH backends.
    class CV_EXPORTS PoolingLayerInt8 : public PoolingLayer
    {
    public:
        int input_zp, output_zp;
        float input_sc, output_sc;
        static Ptr<PoolingLayerInt8> create(const LayerParams& params);
    };

    // New-engine int8 pooling with block memory layout (DATA_LAYOUT_BLOCK).
    // Created by the QDQ graph fusion pass (graph_fusion_qdq.cpp) when it
    // detects a DequantizeLinear -> Pooling -> QuantizeLinear pattern.
    // Uses optimised SIMD kernels; OPENCV (CPU) backend only.
    class CV_EXPORTS Pool2Int8Layer : public Layer
    {
    public:
        static Ptr<Pool2Int8Layer> create(const LayerParams& params);
        static Ptr<Pool2Int8Layer> create(const Pool2Int8Params& params);

        int input_zp, output_zp;
        float input_sc, output_sc;

        std::vector<int> kernel_shape, strides, dilations, pads;
        AutoPadding auto_pad;
        bool ceil_mode;
        bool is_global_pooling;
        bool is_max_pool;
    };

    class CV_EXPORTS AveragePoolLayer : public Layer
    {
    public:
        std::vector<int> kernel_shape, strides, dilations, pads;
        AutoPadding auto_pad;
        bool ceil_mode;
        bool count_include_pad;

        static Ptr<AveragePoolLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS MaxPoolLayer : public Layer
    {
    public:
        std::vector<int> kernel_shape, strides, dilations, pads;
        AutoPadding auto_pad;
        bool ceil_mode;
        int storage_order;

        static Ptr<MaxPoolLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS LpPoolLayer : public Layer
    {
    public:
        std::vector<int> kernel_shape, strides, dilations, pads;
        AutoPadding auto_pad;
        bool ceil_mode;
        int p;

        static Ptr<LpPoolLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS GlobalAveragePoolLayer : public Layer
    {
    public:
        static Ptr<GlobalAveragePoolLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS ReduceLayer : public Layer
    {
    public:
        static Ptr<ReduceLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS Reduce2Layer : public Layer
    {
    public:
        enum class ReduceType
        {
            MAX,
            MIN,
            MEAN,
            SUM,
            L1,
            L2,
            PROD,
            SUM_SQUARE,
            LOG_SUM,
            LOG_SUM_EXP
        };
        ReduceType reduce_type;
        bool keepdims;
        bool noop_with_empty_axes;
        std::vector<int> axes;

        static Ptr<Reduce2Layer> create(const LayerParams& params);
    };

    class CV_EXPORTS SoftmaxLayer : public Layer
    {
    public:
        bool logSoftMax;
        float scale;

        static Ptr<SoftmaxLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS SoftmaxLayerInt8 : public SoftmaxLayer
    {
    public:
        float output_sc;
        int output_zp;
        static Ptr<SoftmaxLayerInt8> create(const LayerParams& params);
    };

    class CV_EXPORTS NegativeLogLikelihoodLossLayer : public Layer
    {
    public:
        LossReduction reduction;
        int ignoreIndex;

        static Ptr<NegativeLogLikelihoodLossLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS SoftmaxCrossEntropyLossLayer : public Layer
    {
    public:
        static Ptr<SoftmaxCrossEntropyLossLayer> create(const LayerParams& params);
        LossReduction reduction;
        int ignoreIndex;
        float labelSmoothing;
        bool softLabel;
    };

    class CV_EXPORTS TopKLayer : public Layer
    {
    public:
        static Ptr<TopKLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS TopK2Layer : public Layer
    {
    public:
        static Ptr<TopK2Layer> create(const LayerParams &params);
    };

//! @}
CV__DNN_INLINE_NS_END
}
}

#endif
