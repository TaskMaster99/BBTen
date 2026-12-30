#include "tensor.hpp"
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace bbt 
{

template<typename T>
Tensor<T> gemm(const Tensor<T>& alpha, const Tensor<T>& A, const Tensor<T>& B, const Tensor<T>& beta, const Tensor<T>& C)
{
    if(A.get_shape().size() != 2 || B.get_shape().size() != 2)
        throw::std::invalid_argument("One of the tensor isn't a matrix");

    if(alpha.get_shape().size() != 0 || beta.get_shape().size() != 0)
        throw::std::invalid_argument("alpha or beta isn't a scalar");

    if(C.get_shape(0) != A.get_shape(0) || C.get_shape(1) != A.get_shape(1))
        throw::std::invalid_argument("C shape incompatible with A or B");

    if(A.get_shape(1) != B.get_shape(0))
        throw::std::invalid_argument("Theses matrices are incompatible");

    auto N = C.get_shape(0);
    auto M = C.get_shape(1);
    auto K = B.get_shape(0);
    std::vector<T> c(N*M, static_cast<T>(0));

    if(C.isFullOfZero())
    {
        for(std::size_t i = 0; i < N; ++i)
        {
            for(std::size_t k = 0; k < K; ++k)
            {
                auto a = A.get_data(i * K + k);
                for(std::size_t j = 0; j < M; ++j)
                {
                    c[i * M + j] += alpha.get_data(0) * a * B.get_data(k * M + j) ;
                }
            }
        }
    }
    else
    {
        std::transform(C.get_data().begin(), C.get_data().end(), c.begin(), [&](T a){return beta.get_data(0) * a;});

        for(std::size_t i = 0; i < N; ++i)
        {
            for(std::size_t k = 0; k < K; ++k)
            {
                auto a = A.get_data(i * K + k);
                for(std::size_t j = 0; j < M; ++j)
                {
                    c[i * M + j] += alpha.get_data(0) * a * B.get_data(k * M + j);
                }
            }
        }  
    }

    Tensor<T> updatedC = {std::vector<std::size_t>{N, M}, std::move(c)};
    updatedC.get_node()->operand = {A.get_node(), B.get_node()};
    updatedC.get_node()->op_type = OP_TYPE::GEMM;

    return updatedC;
}


template<typename T>
Tensor<T> gemm_block(const Tensor<T>& alpha, const Tensor<T>& A, const Tensor<T>& B, const Tensor<T>& beta, const Tensor<T>& C, std::size_t BLOCK_SIZE)
{
    if(A.get_shape().size() != 2 || B.get_shape().size() != 2)
        throw::std::invalid_argument("One of the tensor isn't a matrix");

    if(alpha.get_shape().size() != 0 || beta.get_shape().size() != 0)
        throw::std::invalid_argument("alpha or beta isn't a scalar");

    if(C.get_shape(0) != A.get_shape(0) || C.get_shape(1) != A.get_shape(1))
        throw::std::invalid_argument("C shape incompatible with A or B");

    if(A.get_shape(1) != B.get_shape(0))
        throw::std::invalid_argument("Theses matrices are incompatible");

    auto N = C.get_shape(0);
    auto M = C.get_shape(1);
    auto K = B.get_shape(0);
    std::vector<T> c(N*M, static_cast<T>(0));

    if(C.isFullOfZero())
    {
        for(std::size_t i = 0; i < N; i += BLOCK_SIZE)
        {
            for(std::size_t k = 0; k < K; k += BLOCK_SIZE)
            {
                
                for(std::size_t j = 0; j < M; j += BLOCK_SIZE)
                {
                    const std::size_t min_i = std::min(i + BLOCK_SIZE, N);
                    const std::size_t min_j = std::min(j + BLOCK_SIZE, M);
                    const std::size_t min_k = std::min(k + BLOCK_SIZE, K);

                    for(std::size_t ii = i; ii < min_i; ++ii)
                    {
                        for(std::size_t kk = k; kk < min_k; ++kk)
                        {
                            const auto a = A.get_data(ii * K + kk);
                            for(std::size_t jj = j; jj < min_j; ++jj)
                            {
                                c[ii * M + jj] += alpha.get_data(0) * a * B.get_data(kk * M + jj);
                            }
                        }
                    }
                }
            }
        }
    }
    else
    {
        std::transform(C.get_data().begin(), C.get_data().end(), c.begin(), [&](T a){return beta.get_data(0) * a;});
        for(std::size_t i = 0; i < N; i += BLOCK_SIZE)
        {
            for(std::size_t k = 0; k < K; k += BLOCK_SIZE)
            {
                
                for(std::size_t j = 0; j < M; j += BLOCK_SIZE)
                {
                    const std::size_t min_i = std::min(i + BLOCK_SIZE, N);
                    const std::size_t min_j = std::min(j + BLOCK_SIZE, M);
                    const std::size_t min_k = std::min(k + BLOCK_SIZE, K);

                    for(std::size_t ii = i; ii < min_i; ++ii)
                    {
                        for(std::size_t kk = k; kk < min_k; ++kk)
                        {
                            const auto a = A.get_data(ii * K + kk);
                            for(std::size_t jj = j; jj < min_j; ++jj)
                            {
                                c[ii * M + jj] += alpha.get_data(0) * a * B.get_data(kk * M + jj);
                            }
                        }
                    }
                }
            }
        }
    }

    Tensor<T> updatedC = {std::vector<std::size_t>{N, M}, std::move(c)};
    updatedC.get_node()->operand = {A.get_node(), B.get_node()};
    updatedC.get_node()->op_type = OP_TYPE::GEMM;

    return updatedC;
}

}