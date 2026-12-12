#ifndef INCLUDE_MINI_LLAMA_TENSOR_H_
#define INCLUDE_MINI_LLAMA_TENSOR_H_

#include<vector>
#include<string>
#include<iostream>
namespace llama{
struct Tensor{
    std::vector<float> data;
    std::vector<int> shape;
    Tensor()=default;
    explicit Tensor(const std::vector<int>& input_shape, float fill = 0.0f);
    size_t size() const {return data.size();}//data的数量
    size_t dim() const {return shape.size();}//维度的数量
    size_t FlatIndex(std::vector<int> indices) const;//将多维索引转换为一维索引
    float &At(std::vector<int> indices);//通过多维索引访问元素
    const float &At(std::vector<int> indices) const;//通过多维索引访问元素（const版本）
    float &At1(int i);//通过一维索引访问元素
    const float &At1(int i) const;//通过一维索引访问元素（const版本）
    float &At2(int i, int j);//通过二维索引访问元素
    const float &At2(int i, int j) const;//通过二维索引访问元素（const版本）
    float &At3(int i, int j, int k);//通过三维索引访问元素
    const float &At3(int i, int j, int k) const;//通过三维索引访问元素（const版本）
    float &At4(int i, int j, int k, int l);//通过四维索引访问元素
    const float &At4(int i, int j, int k, int l) const;//通过四维索引访问元素（const版本）
    float* RowPtr(int row);//获取指定行的指针
    const float* RowPtr(int row) const;//获取指定行的指针（const版本）
    void AssertShape(std::vector<int> expected_shape, const char* who = nullptr) const;//断言形状是否符合预期（who 用于报错时指明是哪个张量）
    Tensor Reshape(std::vector<int> new_shape);//重新调整形状
    float &operator[](int index){return At1(index);}//通过一维索引访问元素（重载[]运算符）
    float operator[](int index) const{return At1(index);}//通过一维索引访问元素（重载[]运算符，const版本）
    std::string ShapeString() const;//返回形状的字符串表示
    void Print(const std::string& name = "",bool print_data = false) const;//打印张量的内容
    Tensor MakeTensor1D(int d0,float fill=0.0f);//创建一维张量  
    Tensor MakeTensor2D(int d0,int d1,float fill=0.0f);//创建二维张量
    Tensor MakeTensor3D(int d0,int d1,int d2,float fill=0.0f);//创建三维张量
    Tensor MakeTensor4D(int d0,int d1,int d2,int d3,float fill=0.0f);//创建四维张量
};
} // namespace llama
#endif // INCLUDE_MINI_LLAMA_TENSOR_H_
