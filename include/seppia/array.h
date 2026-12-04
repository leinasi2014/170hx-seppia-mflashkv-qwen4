#pragma once

#include <array>
#include <cstddef>
#include <utility>

namespace seppia {
namespace detail {

template <class T, std::size_t N, std::size_t... I>
constexpr std::array<T, N> to_array_impl(const T (&src)[N], std::index_sequence<I...>) {
    return {{src[I]...}};
}

}  // namespace detail

// nvcc 12.4 rejects constexpr std::to_array of a braced temporary ("expired storage").
template <class T, std::size_t N>
constexpr std::array<T, N> to_array(const T (&src)[N]) {
    return detail::to_array_impl(src, std::make_index_sequence<N>{});
}

}  // namespace seppia
