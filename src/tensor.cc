#include"tensor.h"
#include <stdexcept>
namespace llama{
    namespace{
        const char* CallerName(const char* caller) {
             return caller == nullptr ? "Tensor" : caller;
        }
        std::string ShapeToString(const std::vector<int>& shape){//将形状转换为字符串表示
            std::string out="[";
            for(size_t i=0;i<shape.size();i++){
                out+=std::to_string(shape[i]);
                if(i!=shape.size()-1){
                    out+=", ";
                }
            }
            out+="]";
            return out;
        }
        void CheckRank(const Tensor& tensor, int expected_rank, const std::string& tensor_name){//检查张量的秩是否符合预期
            if(static_cast<int>(tensor.dim())!=expected_rank){
                throw std::runtime_error(std::string(CallerName(tensor_name.c_str()))+": Tensor rank mismatch: expected "+std::to_string(expected_rank)+", got "+std::to_string(tensor.dim()));
            }
        }
        void CheckAxIsIndex(const Tensor& tensor, int axis,int flat_index, const std::string& tensor_name){//检查轴是否是有效的索引
            const int dim=tensor.shape[axis];
            if(flat_index<0||flat_index>=dim){
                throw std::runtime_error("Flat index out of bounds for tensor "+tensor_name+": index "+std::to_string(flat_index)+" is out of range [0, "+std::to_string(dim-1)+"]");
            }
        }
        size_t CheckedNumel(const std::vector<int>& shape){//检查形状的元素数量是否溢出
            size_t numel=1;
            for(int dim:shape){
                if(dim<=0){
                    throw std::runtime_error("Invalid dimension size: "+std::to_string(dim));
                }
                if(numel>SIZE_MAX/dim){
                    throw std::runtime_error("Tensor size overflow: product of dimensions exceeds SIZE_MAX");
                }
                numel*=dim;
            }
            return numel;
        }
    }//namespace

     Tensor::Tensor(const std::vector<int>& input_shape, float fill): shape(input_shape) {
            size_t total=CheckedNumel(shape);
            data.resize(total,fill);
        }
    size_t Tensor::FlatIndex(std::vector<int> indices) const{
        size_t index=0;
        size_t stride=1;
        for(int i=shape.size()-1;i>=0;i--){
            index+=indices[i]*stride;
            stride*=shape[i];
        }
        return index;
    }
    float &Tensor::At(std::vector<int> indices){
        return data[FlatIndex(indices)];
    }
    const float &Tensor::At(std::vector<int> indices) const{
        return data[FlatIndex(indices)];
    }
    float &Tensor::At1(int i){
        return data[i];
    }
    const float &Tensor::At1(int i) const{
        return data[i];
    }
    float &Tensor::At2(int i, int j){
        return data[i*shape[1]+j];
    }
    const float &Tensor::At2(int i, int j) const{
        return data[i*shape[1]+j];
    }
    float &Tensor::At3(int i, int j, int k){
        return data[i*shape[1]*shape[2]+j*shape[2]+k];
    }
    const float &Tensor::At3(int i, int j, int k) const{
        return data[i*shape[1]*shape[2]+j*shape[2]+k];
    }
    float &Tensor::At4(int i, int j, int k, int l){
        return data[i*shape[1]*shape[2]*shape[3]+j*shape[2]*shape[3]+k*shape[3]+l];
    }
    const float &Tensor::At4(int i, int j, int k, int l) const{
        return data[i*shape[1]*shape[2]*shape[3]+j*shape[2]*shape[3]+k*shape[3]+l];
    }
    float* Tensor::RowPtr(int row){
        CheckRank(*this,2,"RowPtr");
        CheckAxIsIndex(*this,0,row,"RowPtr");
        return &data[row*shape[1]];
    }
    const float* Tensor::RowPtr(int row) const{
        CheckRank(*this,2,"RowPtr");
        CheckAxIsIndex(*this,0,row,"RowPtr");
        return &data[row*shape[1]];
    }
    void Tensor::AssertShape(std::vector<int> expected_shape, const char* who) const{
        if(shape!=expected_shape){
            const std::string prefix = (who == nullptr) ? std::string() : std::string(who) + ": ";
            throw std::runtime_error(prefix+"Tensor shape mismatch: expected "+ShapeToString(expected_shape)+", got "+ShapeToString(shape));
        }
    }
    Tensor Tensor::Reshape(std::vector<int> new_shape){
        size_t new_total=CheckedNumel(new_shape);
        if(new_total!=data.size()){
            throw std::runtime_error("Reshape failed: total number of elements does not match. Current size: "+std::to_string(size())+", new size: "+std::to_string(new_total));
        }
        Tensor new_tensor;
        new_tensor.data=data;
        new_tensor.shape=new_shape;
        return new_tensor;
    }
    std::string Tensor::ShapeString() const{
        return ShapeToString(shape);
    }
    void Tensor::Print(const std::string& name,bool print_data) const{
        if(!name.empty()){
            std::cout<<name<<": ";
        }
        std::cout<<"Shape: "<<ShapeString()<<", Size: "<<size()<<"\n";
        if(print_data){
            std::cout<<"Data: [";
            for(size_t i=0;i<data.size();i++){
                std::cout<<data[i];
                if(i!=data.size()-1){
                    std::cout<<", ";
                }
            }
            std::cout<<"]\n";
        }
    }
    Tensor Tensor::MakeTensor1D(int d0,float fill){
        Tensor tensor;
        tensor.shape={d0};
        tensor.data.resize(d0,fill);
        return tensor;
    }
    Tensor Tensor::MakeTensor2D(int d0,int d1,float fill){
        Tensor tensor;
        tensor.shape={d0,d1};
        tensor.data.resize(d0*d1,fill);
        return tensor;
    }
    Tensor Tensor::MakeTensor3D(int d0,int d1,int d2,float fill){
        Tensor tensor;
        tensor.shape={d0,d1,d2};
        tensor.data.resize(d0*d1*d2,fill);
        return tensor;
    }
    Tensor Tensor::MakeTensor4D(int d0,int d1,int d2,int d3,float fill){
        Tensor tensor;
        tensor.shape={d0,d1,d2,d3};
        tensor.data.resize(d0*d1*d2*d3,fill);
        return tensor;
    }
}