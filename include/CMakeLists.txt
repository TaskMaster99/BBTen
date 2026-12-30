add_library(bbt INTERFACE)

set(MY_HEADERS
  ${CMAKE_CURRENT_SOURCE_DIR}/tensor.hpp
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel.hpp
)

set(COMPILE_CONFIG -O3 -Wextra -Wall -Werror -march=native)

target_sources(bbt
  INTERFACE
  FILE_SET HEADERS
  BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
  FILES ${MY_HEADERS} 
)

target_compile_options(bbt INTERFACE ${COMPILE_CONFIG})