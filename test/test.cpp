#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cstddef>
#include "tensor.hpp"
#include "kernel.hpp"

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

TEST_CASE( "Tensor binary operation scalar", "[Tensor]" )
{
    bbt::Tensor<double> A  = 
    {
        {},{2}
    };

    bbt::Tensor<double> B  = 
    {
        {},{3.5}
    };

    auto C = A + B;
    auto D = A - B;
    auto E = A * B;
    auto F = A / B;


    REQUIRE(C.get_shape().empty());
    REQUIRE(C.get_stride().empty());
    REQUIRE(C.get_data()   == std::vector<double>{5.5});

    REQUIRE(D.get_shape().empty());
    REQUIRE(D.get_stride().empty());
    REQUIRE(D.get_data()   == std::vector<double>{-1.5});    

    REQUIRE(E.get_shape().empty());
    REQUIRE(E.get_stride().empty());
    REQUIRE(E.get_data()   == std::vector<double>{7});

    REQUIRE(F.get_shape().empty());
    REQUIRE(F.get_stride().empty());
    REQUIRE(F.get_data()   == std::vector<double>{0.5714285714285714});
}

TEST_CASE( "Tensor binary operation 1D", "[Tensor]" )
{
    bbt::Tensor<double> A  = 
    {
        {3},{1, 2, 3}
    };

    bbt::Tensor<double> B  = 
    {
        {3},{1, 2, 3}
    };

    auto C = A + B;
    auto D = A - B;
    auto E = A * B;
    auto F = A / B;


    REQUIRE(C.get_shape()   == std::vector<std::size_t>{3});
    REQUIRE(C.get_stride()  == std::vector<std::size_t>{1});
    REQUIRE(C.get_data()    == std::vector<double>{2, 4, 6});

    REQUIRE(D.get_shape()   == std::vector<std::size_t>{3});
    REQUIRE(D.get_stride()  == std::vector<std::size_t>{1});
    REQUIRE(D.get_data()    == std::vector<double>{0, 0, 0});

    REQUIRE(E.get_shape()   == std::vector<std::size_t>{3});
    REQUIRE(E.get_stride()  == std::vector<std::size_t>{1});
    REQUIRE(E.get_data()    == std::vector<double>{1, 4, 9});

    REQUIRE(F.get_shape()   == std::vector<std::size_t>{3});
    REQUIRE(F.get_stride()  == std::vector<std::size_t>{1});
    REQUIRE(F.get_data()    == std::vector<double>{1, 1, 1});
}

TEST_CASE( "Tensor binary operation 2D", "[Tensor]" )
{
    bbt::Tensor<double> A  = 
    {
        {3,3},
        {
            1, 2, 3,
            1, 2, 3,
            1, 2, 3
        }
    };

    bbt::Tensor<double> B  = 
    {
        {3,3},
        {
            1, 2, 3,
            1, 2, 3,
            1, 2, 3
        }
    };

    auto C = A + B;
    auto D = A - B;
    auto E = A * B;
    auto F = A / B;


    REQUIRE(C.get_shape()   == std::vector<std::size_t>{3, 3});
    REQUIRE(C.get_stride()  == std::vector<std::size_t>{3,1});
    REQUIRE(C.get_data()    == std::vector<double>{2, 4, 6, 2, 4, 6, 2, 4, 6});

    REQUIRE(D.get_shape()   == std::vector<std::size_t>{3, 3});
    REQUIRE(D.get_stride()  == std::vector<std::size_t>{3,1});
    REQUIRE(D.get_data()    == std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0});

    REQUIRE(E.get_shape()   == std::vector<std::size_t>{3, 3});
    REQUIRE(E.get_stride()  == std::vector<std::size_t>{3, 1});
    REQUIRE(E.get_data()    == std::vector<double>{1, 4, 9, 1, 4, 9, 1, 4, 9});

    REQUIRE(F.get_shape()   == std::vector<std::size_t>{3, 3});
    REQUIRE(F.get_stride()  == std::vector<std::size_t>{3, 1});
    REQUIRE(F.get_data()    == std::vector<double>{1, 1, 1, 1, 1, 1, 1, 1, 1});
}


TEST_CASE( "Tensor binary operation 3D", "[Tensor]" )
{
    bbt::Tensor<double> A  = 
    {
        {3,3, 3},
        {
            1, 2, 3,
            1, 2, 3,
            1, 2, 3,

            1, 2, 3,
            1, 2, 3,
            1, 2, 3,

            1, 2, 3,
            1, 2, 3,
            1, 2, 3
        }
    };

    bbt::Tensor<double> B  = 
    {
        {3,3, 3},
        {
            1, 2, 3,
            1, 2, 3,
            1, 2, 3,

            1, 2, 3,
            1, 2, 3,
            1, 2, 3,

            1, 2, 3,
            1, 2, 3,
            1, 2, 3
        }
    };

    auto C = A + B;
    auto D = A - B;
    auto E = A * B;
    auto F = A / B;


    REQUIRE(C.get_shape()   == std::vector<std::size_t>{3, 3, 3});
    REQUIRE(C.get_stride()  == std::vector<std::size_t>{9, 3,1});
    REQUIRE(C.get_data()    == std::vector<double>
    {
        2, 4, 6, 
        2, 4, 6, 
        2, 4, 6,
    
        2, 4, 6, 
        2, 4, 6, 
        2, 4, 6,

        2, 4, 6, 
        2, 4, 6, 
        2, 4, 6
    }
    );

    REQUIRE(D.get_shape()   == std::vector<std::size_t>{3, 3, 3});
    REQUIRE(D.get_stride()  == std::vector<std::size_t>{9,3,1});
    REQUIRE(D.get_data()    == std::vector<double>
    {
        0, 0, 0, 
        0, 0, 0, 
        0, 0, 0,
    
        0, 0, 0, 
        0, 0, 0, 
        0, 0, 0,

        0, 0, 0, 
        0, 0, 0, 
        0, 0, 0
    }
    );

    REQUIRE(E.get_shape()   == std::vector<std::size_t>{3, 3, 3});
    REQUIRE(E.get_stride()  == std::vector<std::size_t>{9, 3, 1});
    REQUIRE(E.get_data()    == std::vector<double>
    {
        1, 4, 9, 
        1, 4, 9, 
        1, 4, 9,

        1, 4, 9, 
        1, 4, 9, 
        1, 4, 9,

        1, 4, 9, 
        1, 4, 9, 
        1, 4, 9
    }
    );

    REQUIRE(F.get_shape()   == std::vector<std::size_t>{3, 3, 3});
    REQUIRE(F.get_stride()  == std::vector<std::size_t>{9, 3, 1});
    REQUIRE(F.get_data()    == std::vector<double>
    {
        1, 1, 1, 
        1, 1, 1, 
        1, 1, 1,

        1, 1, 1, 
        1, 1, 1, 
        1, 1, 1,

        1, 1, 1, 
        1, 1, 1, 
        1, 1, 1
    });
}


TEST_CASE( "Tensor gemm operation 2D", "[Tensor]" )
{
    bbt::Tensor<double> A  = 
    {
        {3,3},
        {
            1, 2, 3,
            1, 2, 3,
            1, 2, 3
        }
    };

    bbt::Tensor<double> B  = 
    {
        {3,3},
        {
            1, 2, 3,
            1, 2, 3,
            1, 2, 3
        }
    };

    bbt::Tensor<double> CZero  = 
    {
        {3,3},
        {
            0, 0, 0,
            0, 0, 0,
            0, 0, 0
        }
    };

    bbt::Tensor<double> CNonZero  = 
    {
        {3,3},
        {
            2.3, 0.5, 8,
            1, 0, 0,
            0, 3, 1
        }
    };

    bbt::Tensor<double> alpha = 
    {
        {},
        {4.5}
    };

    bbt::Tensor<double> beta = 
    {
        {},
        {0.5}
    };

    auto C1 = bbt::gemm(alpha, A, B, beta, CZero);
    auto C2 = bbt::gemm(alpha, A, B, beta, CNonZero);

    auto C3 = bbt::gemm_block(alpha, A, B, beta, CZero, 32);
    auto C4 = bbt::gemm_block(alpha, A, B, beta, CNonZero, 32);

    REQUIRE(C1.get_shape()   == std::vector<std::size_t>{3, 3});
    REQUIRE(C1.get_stride()  == std::vector<std::size_t>{3,1});
    REQUIRE(C1.get_data()    == std::vector<double>{27, 54, 81, 27, 54, 81, 27, 54, 81});

    REQUIRE(C2.get_shape()   == std::vector<std::size_t>{3, 3});
    REQUIRE(C2.get_stride()  == std::vector<std::size_t>{3,1});
    REQUIRE(C2.get_data()    == std::vector<double>{28.15, 54.25, 85, 27.5, 54, 81, 27, 55.5, 81.5});

    REQUIRE(C3.get_shape()   == std::vector<std::size_t>{3, 3});
    REQUIRE(C3.get_stride()  == std::vector<std::size_t>{3,1});
    REQUIRE(C3.get_data()    == std::vector<double>{27, 54, 81, 27, 54, 81, 27, 54, 81});

    REQUIRE(C4.get_shape()   == std::vector<std::size_t>{3, 3});
    REQUIRE(C4.get_stride()  == std::vector<std::size_t>{3,1});
    REQUIRE(C4.get_data()    == std::vector<double>{28.15, 54.25, 85, 27.5, 54, 81, 27, 55.5, 81.5});
}