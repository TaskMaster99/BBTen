#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
#include <numeric>
#include <memory>
#include <print>
#include <span>

constexpr float tolerance = 1e-8;
constexpr float max_tolerance = 1e-16;


namespace bbt {

enum OP_TYPE
{
    NONE,
    PLUS,
    SUB,
    MUL,
    DIV,
    GEMM
};

/**
 * @brief Tensor node struct which handle different dimension. The value are stored in flat data vector
 * @param data flat array containing tensor values
 * @param shape array containing the dimension of the tensor
 * @param stride array containing the strides of the tensor 
 * @param operand pointers to childs/operends TensorNode
 * @tparam T datatype
 */
template<typename T>
struct TensorNode
{
    std::vector<T>                              data;
    std::vector<std::size_t>                    shape;
    std::vector<std::size_t>                    stride;
    std::vector<std::shared_ptr<TensorNode<T>>> operand;
    std::size_t                                 flat_size;
    bool                                        isFullOfZero;
    OP_TYPE                                     op_type = OP_TYPE::NONE;
};


template<typename T>
class Tensor
{

    private:
    std::shared_ptr<TensorNode<T>> node;

    void constructor_helper()
    {
        node->stride.resize(node->shape.size());
        std::size_t total_size = 1ULL;
        bool has_zero          = false;
        for(auto start = node->shape.rbegin(); start != node->shape.rend();++start)
        {
            if(!*start)
            {
                total_size = 0ULL;
                has_zero   = true;
                break;
            }
        }

        for(const auto& d : node->data)
        {
            if(d < static_cast<T>(0) || d > static_cast<T>(max_tolerance))
            {
                node->isFullOfZero = false;
                break;
            }
        }

        if(!has_zero)
        {
            std::size_t i = node->stride.size();
            for(auto start = node->shape.rbegin(); start != node->shape.rend();++start)
            {
                if(total_size > std::numeric_limits<std::size_t>::max()/(*start))
                    throw::std::invalid_argument("Overflow on the shape");

                node->stride[--i] = total_size;
                total_size *= *start;
            }   
        }

        if(total_size != node->data.size())
            throw::std::invalid_argument("Incompatibility between the shape and the data size");

        node->flat_size = total_size;
    }

    friend Tensor binary_operation(
        const Tensor& A, 
        const Tensor& B,
        OP_TYPE op_type,
        auto op
    )
    {
        std::vector<T> data(A.node->data.size());

        for(std::size_t i = 0; i < data.size(); ++i)
        {
            data[i] = op(A.node->data[i], B.node->data[i]);
        }

        Tensor C =  {A.node->shape, data};

        C.node->operand = {A.node, B.node};
        C.node->op_type = op_type;

        return C;
    }

    public:
    Tensor(
        const std::vector<std::size_t>& s,
        const std::vector<T>& d
    ) : node(std::make_shared<TensorNode<T>>(TensorNode<T>()))
    {
        node->shape = s;
        node->data = d;
        constructor_helper();
    }

    Tensor(
        std::vector<std::size_t>&& s,
        std::vector<T>&& d
    ) : node(std::make_shared<TensorNode<T>>(TensorNode<T>()))
    {
        node->shape = std::move(s);
        node->data  = std::move(d);
        constructor_helper();
    }


    const T& get_data(std::size_t flat_index) const
    {
        if(flat_index >= node->flat_size)
            throw::std::invalid_argument("Index out of size");
        return node->data[flat_index];
    }

    T& get_data(std::size_t flat_index)
    {
        if(flat_index >= node->flat_size)
            throw::std::invalid_argument("Index out of size");
        return node->data[flat_index];
    }

    const std::vector<T>& get_data() const 
    {
        return node->data;
    }

    std::vector<T>& get_data() 
    {
        return node->data;
    }

    const std::shared_ptr<TensorNode<T>>& get_node() const 
    {
        return node;
    }

    std::shared_ptr<TensorNode<T>>& get_node() 
    {
        return node;
    }

    const std::vector<std::shared_ptr<TensorNode<T>>>& get_operand() const 
    {
        return node->operand;
    }

    std::vector<std::shared_ptr<TensorNode<T>>>& get_operand() 
    {
        return node->operand;
    }    

    const std::size_t& get_shape(const std::size_t flat_index) const 
    {
        if(flat_index >= node->flat_size)
            throw::std::invalid_argument("Index out of size");
        return node->shape[flat_index];
    }

    std::size_t& get_shape(const std::size_t flat_index) 
    {
        if(flat_index >= node->flat_size)
            throw::std::invalid_argument("Index out of size");
        return node->shape[flat_index];
    }

    const std::vector<std::size_t>& get_shape() const 
    {
        return node->shape;
    }

    std::vector<std::size_t>& get_shape() 
    {
        return node->shape;
    }

    const std::size_t& get_stride(const std::size_t flat_index) const 
    {
        if(flat_index >= node->flat_size)
            throw::std::invalid_argument("Index out of size");
        return node->stride[flat_index];
    }

    std::size_t& get_stride(const std::size_t flat_index) 
    {
        if(flat_index >= node->flat_size)
            throw::std::invalid_argument("Index out of size");
        return node->stride[flat_index];
    }

    const std::vector<std::size_t>& get_stride() const 
    {
        return node->stride;
    }

    std::vector<std::size_t>& get_stride() 
    {
        return node->stride;
    }

    bool isFullOfZero() const
    {
        return node->isFullOfZero;
    }
  

    template<typename... Indices>
    const T& operator()(Indices... index) const
    {
        std::vector<std::size_t> ind = {static_cast<std::size_t>(index)...};

        std::size_t flat_index = std::inner_product(ind.begin(), ind.end(), node->stride.begin(), 0ULL);

        if(flat_index >= node->data.size())
            throw::std::invalid_argument("Indices out of size");

        return node->data[flat_index];
    }

    template<typename... Indices>
    T& operator()(Indices... index)
    {
        std::vector<std::size_t> ind = {static_cast<std::size_t>(index)...};

        std::size_t flat_index = std::inner_product(ind.begin(), ind.end(), node->stride.begin(), 0ULL);

        if(flat_index >= node->data.size())
            throw::std::invalid_argument("Indices out of size");

        return node->data[flat_index];
    }

    Tensor operator+(const Tensor& A)
    {
        return binary_operation(
            *this, 
            A,
            OP_TYPE::PLUS,
            [](const T a, const T b)->T
            {
                return a + b;
            }
        );
    }

    Tensor operator-(const Tensor& A)
    {
        return binary_operation(
            *this, 
            A,
            OP_TYPE::SUB,
            [](const T a, const T b)->T
            {
                return a - b;
            }
        );
    }

    Tensor operator*(const Tensor& A)
    {
        return binary_operation(
            *this, 
            A,
            OP_TYPE::MUL,
            [](const T a, const T b)->T
            {
                return a * b;
            }
        );
    }

    Tensor operator/(const Tensor& A)
    {
        return binary_operation(
            *this, 
            A,
            OP_TYPE::DIV,
            [](const T a, const T b)->T
            {
                if(static_cast<T>(0) <= b  && b <= static_cast<T>(tolerance))
                    throw::std::runtime_error("Division by zero forbidden");
                return a / b;
            }
        );
    }

};

}