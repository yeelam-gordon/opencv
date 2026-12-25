// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_CORE_PARALLEL_FOR_PRIVATE_HPP
#define OPENCV_CORE_PARALLEL_FOR_PRIVATE_HPP

#include <opencv2/core/utility.hpp>

namespace cv { namespace detail {

// The synchronous call joins all stripes before the worker goes out of scope.
// Share one body type instead of instantiating std::function's ownership code for every kernel.
class ParallelBodyRef final : public ParallelLoopBody
{
    const void* context;
    void (*invoke)(const void*, const Range&);

    template<class F>
    explicit ParallelBodyRef(const F& worker) : context(&worker), invoke([](const void* p, const Range& r) {
        (*static_cast<const F*>(p))(r);
    }) {}

    void operator()(const Range& r) const override { invoke(context, r); }

public:
    template<class F>
    static void run(const Range& range, const F& worker, double nstripes = -1.)
    {
        parallel_for_(range, ParallelBodyRef(worker), nstripes);
    }
};

}} // namespace cv::detail

#endif
