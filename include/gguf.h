#ifndef INCLUDE_MINI_LLAMA_GGUF_H
#define INCLUDE_MINI_LLAMA_GGUF_H

#include<string>
#include <vector>
#include <cstdint>
namespace llama{
    // 编号必须与 GGML 的 ggml_type 完全一致（见 ggml-org/ggml 的 docs/gguf.md）。
    // 注意 4、5 是已被移除的 Q4_2/Q4_3，所以 Q5_0 从 6 开始，中间是空档。
    enum GgmlType:uint32_t{
        GGML_TYPE_F32=0,
        GGML_TYPE_F16=1,
        GGML_TYPE_Q4_0=2,
        GGML_TYPE_Q4_1=3,
        // 4 = Q4_2（已移除）, 5 = Q4_3（已移除）
        GGML_TYPE_Q5_0=6,
        GGML_TYPE_Q5_1=7,
        GGML_TYPE_Q8_0=8,
        GGML_TYPE_Q8_1=9,
        GGML_TYPE_Q2_K=10,
        GGML_TYPE_Q3_K=11,
        GGML_TYPE_Q4_K=12,
        GGML_TYPE_Q5_K=13,
        GGML_TYPE_Q6_K=14,
        GGML_TYPE_Q8_K=15
    };
const char* GgmlTypeName(uint32_t type);//获取GgmlType的名称
enum GgufValueType:uint32_t{
        kGufTypeUint8=0,
        kGufTypeInt8=1,
        kGufTypeUint16=2,
        kGufTypeInt16=3,
        kGufTypeUint32=4,
        kGufTypeInt32=5,
        kGufTypeFloat32=6,
        kGufTypeBool=7,
        kGufTypeString=8,
        kGufTypeArray=9,
        kGufTypeUint64=10,
        kGufTypeInt64=11,
        kGufTypeFloat64=12
    };
    const char* GgufValueTypeName(uint32_t type);//获取GgufValueType的名称
struct GgufTensorInfo{//GGUF张量信息
    std::string name;
    std::vector<uint64_t> shape;//张量的形状
    uint32_t type=0;//GGML数据类型
    uint64_t offset=0;//数据在文件中的偏移量
};
struct GgufMetadataKv{//GGUF元数据KV
    std::string key;//元数据的键
    uint32_t type=0;//元数据的值类型
    std::string value_str;//元数据的字符串值
};
struct GgufReader{
    uint32_t version=0;//GGUF文件版本
    uint64_t n_tensors=0;//张量数量
    uint64_t n_metadata=0;//元数据数量
    std::vector<GgufTensorInfo> tensors;//GGUF张量信息列表
    std::vector<GgufMetadataKv> metadata;//GGUF元数据KV列表
    uint64_t data_offset=0;//数据在文件中的偏移量
    std::string load_error;//加载错误信息
    bool Load(const std::string& path);//加载GGUF文件
};
void PrintGgufInfo(const GgufReader& reader);//打印GGUF文件信息
std::vector<uint8_t> ReadGgufTensorRaw(const std::string& path,const GgufTensorInfo& tensor_info,uint64_t data_offset);//读取GGUF张量的原始数据
//按照需求读取GGUF张量的原始数据
bool GgufTensorDataSize(const GgufTensorInfo& tensor_info,uint64_t& data_size);//计算GGUF张量数据的大小
// 元数据查询：都按"文件路径"重新扫描文件头，找到键后把值读出来。
// 找不到键、类型不符、文件损坏都返回 false（out 不被修改）。
bool GgufGetMetadataInt(const std::string& path,const std::string& key,int64_t& out);//获取GGUF元数据的整数值
bool GgufGetMetadataFloat(const std::string& path,const std::string& key,double& out);//获取GGUF元数据的浮点值
bool GgufGetMetadataString(const std::string& path,const std::string& key,std::string& out);//获取GGUF元数据的字符串值
bool GgufGetMetadataStringArray(const std::string& path,const std::string& key,std::vector<std::string>& out);//获取GGUF元数据的字符串数组值
bool GgufGetMetadataIntArray(const std::string& path,const std::string& key,std::vector<int64_t>& out);//获取GGUF元数据的整数数组值

}
#endif