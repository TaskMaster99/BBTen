#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
#include <numeric>
#include <print>
#include <span>


namespace bbt {

/**
 * @brief Tensor class which handle different dimension. The value are stored in flat data vector
 * @param data flat array containing tensor values
 * @param shape array containing the dimension of the tensor
 * @param stride array containing the strides of the tensor 
 * @tparam T datatype
 */
template<typename T>
class Tensor
{

    private:
    std::vector<T>           data;
    std::vector<std::size_t> shape;
    std::vector<std::size_t> stride;

    void constructor_helper()
    {
        std::size_t total_size = 1ULL;
        bool has_zero          = false;
        for(auto start = shape.rbegin(); start != shape.rend();++start)
        {
            if(!*start)
            {
                total_size = 0ULL;
                has_zero   = true;
                break;
            }
        }

        if(!has_zero)
        {
            std::size_t i = stride.size();
            for(auto start = shape.rbegin(); start != shape.rend();++start)
            {
                if(total_size > std::numeric_limits<std::size_t>::max()/(*start))
                    throw::std::invalid_argument("Overflow on the shape");

                stride[--i] = total_size;
                total_size *= *start;
            }   
        }

        if(total_size != data.size())
            throw::std::invalid_argument("Incompatibility between the shape and the data size");
    }

    public:
    Tensor(
        const std::vector<std::size_t>& s,
        const std::vector<T>& d
    ) : data(d), shape(s)
    {
        stride.resize(shape.size());

        constructor_helper();
    }

    Tensor(
        std::vector<std::size_t>&& s,
        std::vector<T>&& d
    ) : data(std::move(d)), shape(std::move(s))
    {
        stride.resize(shape.size());

        constructor_helper();
    }


    const std::vector<T>& get_data() const 
    {
        return data;
    }

    std::vector<T>& get_data() 
    {
        return data;
    }

    const std::vector<std::size_t>& get_shape() const 
    {
        return shape;
    }

    std::vector<std::size_t>& get_shape() 
    {
        return shape;
    }

    const std::vector<std::size_t>& get_stride() const 
    {
        return stride;
    }

    std::vector<std::size_t>& get_stride() 
    {
        return stride;
    }

    template<typename... Indices>
    const T& operator()(Indices... index) const
    {
        std::vector<std::size_t> ind = {static_cast<std::size_t>(index)...};

        std::size_t flat_index = std::inner_product(ind.begin(), ind.end(), stride.begin(), 0ULL);

        if(flat_index >= data.size())
            throw::std::invalid_argument("Indices out of size");

        return data[flat_index];
    }

    template<typename... Indices>
    T& operator()(Indices... index)
    {
        std::vector<std::size_t> ind = {static_cast<std::size_t>(index)...};

        std::size_t flat_index = std::inner_product(ind.begin(), ind.end(), stride.begin(), 0ULL);

        if(flat_index >= data.size())
            throw::std::invalid_argument("Indices out of size");

        return data[flat_index];
    }



};

}