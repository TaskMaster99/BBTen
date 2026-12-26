#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cstddef>
#include "tensor.hpp"

TEST_CASE( "Tensor init", "[Tensor]" )
{

    bbt::Tensor<double> A = {
        {},
        {2}
    };

    REQUIRE(A.get_shape().empty());
    REQUIRE(A.get_stride().empty());
    REQUIRE(A.get_data()   == std::vector<double>{2});

    REQUIRE(A(0) == 2);

    bbt::Tensor<double> B = {
        {2},
        {1,2}
    };

    REQUIRE(B.get_shape()  == std::vector<std::size_t>{2});
    REQUIRE(B.get_stride() == std::vector<std::size_t>{1});
    REQUIRE(B.get_data()   == std::vector<double>{1,2});

    REQUIRE(B(0) == 1);
    REQUIRE(B(1) == 2);


    bbt::Tensor<double> C = {
        {2, 2},
        {
            1,2,
            3,4
        }
    };

    REQUIRE(C.get_shape()  == std::vector<std::size_t>{2,2});
    REQUIRE(C.get_stride() == std::vector<std::size_t>{2,1});
    REQUIRE(C.get_data()   == std::vector<double>{1,2,3,4});

    REQUIRE(C(0,0) == 1);
    REQUIRE(C(0,1) == 2);
    REQUIRE(C(1,0) == 3);
    REQUIRE(C(1,1) == 4);

    bbt::Tensor<double> D = {
        {2, 2, 3},
        {
            1,2,3,
            4,5,6,

            7,8,9,
            10,11,12
        }
    };

    REQUIRE(D.get_shape()  == std::vector<std::size_t>{2,2,3});
    REQUIRE(D.get_stride() == std::vector<std::size_t>{6,3,1});
    REQUIRE(D.get_data()   == std::vector<double>{1,2,3,4,5,6,7,8,9,10,11,12});

    REQUIRE(D(0,0,0) == 1);
    REQUIRE(D(0,0,1) == 2);
    REQUIRE(D(0,0,2) == 3);
    REQUIRE(D(0,1,0) == 4);
    REQUIRE(D(0,1,1) == 5);
    REQUIRE(D(0,1,2) == 6);
    REQUIRE(D(1,0,0) == 7);
    REQUIRE(D(1,0,1) == 8);
    REQUIRE(D(1,0,2) == 9);
    REQUIRE(D(1,1,0) == 10);
    REQUIRE(D(1,1,1) == 11);
    REQUIRE(D(1,1,2) == 12);
}