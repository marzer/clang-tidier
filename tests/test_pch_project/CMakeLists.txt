cmake_minimum_required(VERSION 3.20)
project(clang_tidier_test_pch_project LANGUAGES CXX)

add_executable(test_exe main.cpp)
target_precompile_headers(test_exe PRIVATE sign.hpp)
set_target_properties(test_exe PROPERTIES EXPORT_COMPILE_COMMANDS ON)
