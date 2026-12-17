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

#ifndef OPENCV_DNN_DETAIL_LAYERS_INDEXING_HPP
#define OPENCV_DNN_DETAIL_LAYERS_INDEXING_HPP

#include <opencv2/dnn/detail/layers_common.hpp>

namespace cv {
namespace dnn {
CV__DNN_INLINE_NS_BEGIN
//! @addtogroup dnnLayerList
//! @{



    /** @brief GatherND layer
     *
     * GatherND takes two inputs data and indices of rank r >= 1 and q >= 1 respectively,
     * and an optional attribute batch_dims. It gathers slices from data into an output tensor.
     */
    class CV_EXPORTS GatherNDLayer : public Layer
    {
    public:
        static Ptr<GatherNDLayer> create(const LayerParams& params);
    };

    /** @brief Gather layer
     */
    class CV_EXPORTS GatherLayer : public Layer
    {
    public:
        static Ptr<GatherLayer> create(const LayerParams& params);
    };

    // ONNX-compliant implementation of Gather
    class CV_EXPORTS Gather2Layer : public Layer
    {
    public:
        int axis;

        static Ptr<Gather2Layer> create(const LayerParams& params);
    };

    class CV_EXPORTS GatherBlockQuantizedLayer : public Layer
    {
    public:
        int gather_axis;
        int quantize_axis;
        int block_size;
        int bits;

        static Ptr<GatherBlockQuantizedLayer> create(const LayerParams& params);
    };

    /** @brief GatherElements layer
    * GatherElements takes two inputs data and indices of the same rank r >= 1 and an optional attribute axis and works such that:
    *   output[i][j][k] = data[index[i][j][k]][j][k] if axis = 0 and r = 3
    *   output[i][j][k] = data[i][index[i][j][k]][k] if axis = 1 and r = 3
    *   output[i][j][k] = data[i][j][index[i][j][k]] if axis = 2 and r = 3
    *
    * Gather, on the other hand, takes a data tensor of rank r >= 1, and indices tensor of rank q, and works such that:
    *   it gathers the enteries along axis dimension of the input data indexed by indices and concatenates them in an output tensor of rank q + (r - 1)
    *   e.g. If axis = 0, let k = indices[i_{0}, ..., i_{q-1}] then output[i_{0}, ..., i_{q-1}, j_{0}, ..., j_{r-2}] = input[k , j_{0}, ..., j_{r-2}]:
     **/
    class CV_EXPORTS GatherElementsLayer : public Layer
    {
    public:
        static Ptr<GatherElementsLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS OneHotLayer : public Layer
    {
    public:
        int axis;
        static Ptr<OneHotLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS TensorScatterLayer : public Layer
    {
    public:
        static Ptr<TensorScatterLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS ScatterLayer : public Layer
    {
    public:
        static Ptr<ScatterLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS ScatterNDLayer : public Layer
    {
    public:
        static Ptr<ScatterNDLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS UniqueLayer : public Layer
    {
    public:
        static Ptr<UniqueLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS NonZeroLayer : public Layer
    {
    public:
        static Ptr<NonZeroLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS CompressLayer : public Layer
    {
    public:
        static Ptr<CompressLayer> create(const LayerParams& params);
    };

    class CV_EXPORTS TriluLayer : public Layer
    {
    public:
        static Ptr<TriluLayer> create(const LayerParams& params);
    };

//! @}
CV__DNN_INLINE_NS_END
}
}

#endif
