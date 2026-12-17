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

#ifndef OPENCV_DNN_DETAIL_LAYERS_ATTENTION_HPP
#define OPENCV_DNN_DETAIL_LAYERS_ATTENTION_HPP

#include <opencv2/dnn/detail/layers_common.hpp>

namespace cv {
namespace dnn {
CV__DNN_INLINE_NS_BEGIN
//! @addtogroup dnnLayerList
//! @{



    class CV_EXPORTS AttentionLayer : public Layer {
     public:
        static Ptr<AttentionLayer> create(const LayerParams &params);
    };

    // Scaled-dot-product attention on pre-projected, pre-reshaped Q / K^T / V.
    class CV_EXPORTS SDPALayer : public Layer {
     public:
        static Ptr<SDPALayer> create(const LayerParams &params);
    };

    class CV_EXPORTS RotaryEmbeddingLayer : public Layer {
     public:
        static Ptr<RotaryEmbeddingLayer> create(const LayerParams &params);
    };

    class CV_EXPORTS AttentionOnnxAiLayer : public Layer {
     public:
        int kv_num_heads;
        // False when the node carries its own KV history in the graph (GroupQueryAttention).
        bool paged_cache_supported = true;

        static Ptr<AttentionOnnxAiLayer> create(const LayerParams &params);
    };

    class CV_EXPORTS LinearAttentionLayer : public Layer {
     public:
        static Ptr<LinearAttentionLayer> create(const LayerParams &params);
    };

    class CV_EXPORTS FlexAttentionLayer : public Layer {
     public:
        static Ptr<FlexAttentionLayer> create(const LayerParams &params);
    };

//! @}
CV__DNN_INLINE_NS_END
}
}

#endif
