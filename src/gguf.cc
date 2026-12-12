#include "gguf.h"
#include <fstream>
#include <sstream>
#include <cstring>
#include <unordered_set>
#include<iostream>
#include<limits>
namespace llama{
const char* GgmlTypeName(uint32_t type){
    switch(type){
        case GGML_TYPE_F32:return "f32";
        case GGML_TYPE_F16:return "f16";
        case GGML_TYPE_Q4_0:return "q4_0";
        case GGML_TYPE_Q4_1:return "q4_1";
        case GGML_TYPE_Q5_0:return "q5_0";
        case GGML_TYPE_Q5_1:return "q5_1";
        case GGML_TYPE_Q8_0:return "q8_0";
        case GGML_TYPE_Q8_1:return "q8_1";
        case GGML_TYPE_Q2_K:return "q2_k";
        case GGML_TYPE_Q3_K:return "q3_k";
        case GGML_TYPE_Q4_K:return "q4_k";
        case GGML_TYPE_Q5_K:return "q5_k";
        case GGML_TYPE_Q6_K:return "q6_k";
        case GGML_TYPE_Q8_K:return "q8_k";
        default:return "unknown";
    }
}
const char* GgufValueTypeName(uint32_t type){
    switch(type){
        case kGufTypeUint8:return "uint8";
        case kGufTypeInt8:return "int8";
        case kGufTypeUint16:return "uint16";
        case kGufTypeInt16:return "int16";
        case kGufTypeUint32:return "uint32";
        case kGufTypeInt32:return "int32";
        case kGufTypeFloat32:return "float32";
        case kGufTypeBool:return "bool";
        case kGufTypeString:return "string";
        case kGufTypeArray:return "array";
        case kGufTypeUint64:return "uint64";
        case kGufTypeInt64:return "int64";
        case kGufTypeFloat64:return "float64";
        default:return "unknown";
    }
}
namespace{
    constexpr uint64_t kDefaultAlignment=32;//默认对齐方式为32字节
    constexpr uint64_t kMaxAlignment=1024*1024;//最大对齐方式为1MB
    constexpr uint64_t kMaxStringBytes = 16 * 1024 * 1024;//最大字符串字节数为16MB
    constexpr uint64_t kMaxMetadataEntries = 1000000;//最大元数据条数为100万
    constexpr uint64_t kMaxTensorEntries = 1000000;//最大张量条数为100万
    constexpr uint64_t kMaxArrayElements = 10000000;//最大数组元素数为1000万
    constexpr uint32_t kMaxTensorDims = 8;//最大张量维度为8
    constexpr uint32_t kMinGgufVersion = 2;//支持的最低 GGUF 版本（v1 的计数字段是 uint32，布局不同，不支持）
    constexpr uint32_t kMaxGgufVersion = 3;//支持的最高 GGUF 版本（v3 增加了大端支持，结构与 v2 相同）
    template<typename T>
    bool ReadLe(std::ifstream& file,T& out){//从文件中读取小端格式的数据到out
        char buffer[sizeof(T)];
        if(!file.read(buffer,sizeof(T))){
            return false;
        }
        std ::memcpy(&out,buffer,sizeof(T));
        return true;
    }
    bool ReadU32(std::ifstream& file,uint32_t& out){//从文件中读取小端格式的uint32_t数据到out
        return ReadLe(file,out);
    }
    bool ReadU64(std::ifstream& file,uint64_t& out){//从文件中读取小端格式的uint64_t数据到out
        return ReadLe(file,out);
    }
    bool ReadString(std::ifstream& file,std::string& out,uint64_t max_bytes=kMaxStringBytes){//从文件中读取字符串到out，最大字节数为max_bytes
        uint64_t length=0;
        if(!ReadU64(file,length)){
            return false;
        }
        // 用传进来的上限（之前这里写死了 kMaxStringBytes，max_bytes 参数其实被忽略了）
        if(length>max_bytes||length>static_cast<uint64_t>(std::numeric_limits<std::string::size_type>::max())){
            return false;
        }
        out.resize(length);
        if(!file.read(out.data(),length)&&length>0){
            return false;
        }
        return true;
    }
}//namespace
bool SkipValue(std::ifstream& file,uint32_t type){//跳过文件中的值，根据类型type决定跳过的字节数
    switch(type){
        case kGufTypeUint8:
        case kGufTypeInt8:
            {char temp;return file.read(&temp,1).good();}
        case kGufTypeUint16:
        case kGufTypeInt16:
            {char temp[2];return ReadLe(file,temp);}
        case kGufTypeUint32:
        case kGufTypeInt32:
        case kGufTypeFloat32:
            {char temp[4];return ReadLe(file,temp);}
        case kGufTypeBool:
            {char temp;return file.read(&temp,1).good();}
        case kGufTypeString:{
            std::string temp;
            return ReadString(file,temp);
        }
        case kGufTypeArray:{
            uint32_t elem_type=0;
            uint64_t length=0;
            if(!ReadU32(file,elem_type)||!ReadU64(file,length)){
                return false;
            }
            if(length>kMaxArrayElements){
                return false;
            }
            for(uint64_t i=0;i<length;++i){
                if(!SkipValue(file,elem_type)){
                    return false;
                }
            }
            return true;
        }
        case kGufTypeUint64:
        case kGufTypeInt64:
        case kGufTypeFloat64:
            {char temp[8];return ReadLe(file,temp);}
        default:
            return false;
    }
}
bool MultiplyOverflowChecked(uint64_t a,uint64_t b,uint64_t& out){//检查a*b是否溢出，如果不溢出，将结果存储在out中
    if(a!=0&&b>std::numeric_limits<uint64_t>::max()/a){
        return false;
    }
    out=a*b;
    return true;
}
bool TensorNumel(const GgufTensorInfo& tensor_info,uint64_t& out){//计算张量的元素数量
    out=1;
    for(uint64_t dim:tensor_info.shape){
        if(!MultiplyOverflowChecked(out,dim,out)){
            return false;
        }
    }
    return true;
}

// 每种 GGML 类型的"块"规格：一个块里有多少个元素、这个块占多少字节。
// 非量化类型（F32/F16）就是 1 个元素一块。
// 量化类型是按块存储的（比如 Q4_0 每 32 个元素压成 18 字节：2 字节缩放 + 16 字节 4bit 数据），
// 所以"字节数 = 元素数 × 每元素字节数"这种算法只对 F32/F16 成立。
namespace {
struct TypeTraits{
    uint32_t block_size;//每块包含的元素个数
    uint32_t type_size;//每块占用的字节数
};
bool GetTypeTraits(uint32_t type,TypeTraits& out){
    switch(type){
        case GGML_TYPE_F32: out={1,4}; return true;
        case GGML_TYPE_F16: out={1,2}; return true;
        case GGML_TYPE_Q4_0:out={32,18}; return true;//2 + 16
        case GGML_TYPE_Q4_1:out={32,20}; return true;//2 + 2 + 16
        case GGML_TYPE_Q5_0:out={32,22}; return true;//2 + 4 + 16
        case GGML_TYPE_Q5_1:out={32,24}; return true;//2 + 2 + 4 + 16
        case GGML_TYPE_Q8_0:out={32,34}; return true;//2 + 32
        case GGML_TYPE_Q8_1:out={32,40}; return true;//4 + 4 + 32
        case GGML_TYPE_Q2_K:out={256,84}; return true;//16 + 64 + 2 + 2
        case GGML_TYPE_Q3_K:out={256,110}; return true;//32 + 64 + 12 + 2
        case GGML_TYPE_Q4_K:out={256,144}; return true;//2 + 2 + 12 + 128
        case GGML_TYPE_Q5_K:out={256,176}; return true;//2 + 2 + 12 + 32 + 128
        case GGML_TYPE_Q6_K:out={256,210}; return true;//128 + 64 + 16 + 2
        case GGML_TYPE_Q8_K:out={256,292}; return true;//4 + 256 + 32
        default:return false;
    }
}
}//namespace

bool TensorDataSize(const GgufTensorInfo& tensor_info,uint64_t& out){//计算张量的数据大小
    out=0;
    TypeTraits traits{};
    if(!GetTypeTraits(tensor_info.type,traits)){
        return false;//未知类型，交给调用方报错
    }
    if(tensor_info.shape.empty()){
        return false;
    }
    // GGUF 的量化块是按最内层维度（ne[0] = shape[0]）切的，必须整除
    if(traits.block_size>1&&tensor_info.shape[0]%traits.block_size!=0){
        return false;
    }
    uint64_t numel=0;
    if(!TensorNumel(tensor_info,numel)){
        return false;
    }
    if(numel%traits.block_size!=0){
        return false;
    }
    const uint64_t n_blocks=numel/traits.block_size;//块数
    return MultiplyOverflowChecked(n_blocks,traits.type_size,out);
}

bool AddChecked(uint64_t a,uint64_t b,uint64_t& out){//检查a+b是否溢出，如果不溢出，将结果存储在out中
    if(b>std::numeric_limits<uint64_t>::max()-a){
        return false;
    }
    out=a+b;
    return true;
}

bool ReadValueAsString(std::ifstream& file,uint32_t type,std::string& out){//将文件中的值读取为字符串，根据类型type决定读取的方式
std::ostringstream oss;
    switch(type){
        case kGufTypeUint8:
            {uint8_t value=0;if(!ReadLe(file,value)){return false;}oss<<static_cast<unsigned>(value);break;}
        case kGufTypeInt8:
            {int8_t value;if(!ReadLe(file,value)){return false;}oss<<static_cast<int>(value);break;}
        case kGufTypeUint16:
            {uint16_t value;if(!ReadLe(file,value)){return false;}oss<<value;break ;}
        case kGufTypeInt16:
            {int16_t value;if(!ReadLe(file,value)){return false;}oss<<value;break;}
        case kGufTypeUint32:
            {uint32_t value;if(!ReadLe(file,value)){return false;}oss<<value;break;}
        case kGufTypeInt32:
            {int32_t value;if(!ReadLe(file,value)){return false;}oss<<value;break;}
        case kGufTypeFloat32:
            {float value;if(!ReadLe(file,value)){return false;}oss<<value;break;}
        case kGufTypeBool:
            {uint8_t value;if(!ReadLe(file,value)){return false;}oss<<(value ? "true" : "false");break;}
        case kGufTypeString:
            {return ReadString(file,out);}
            case kGufTypeUint64:
            {uint64_t value;if(!ReadLe(file,value)){return false;}oss<<value;break;}
        case kGufTypeInt64:
            {int64_t value;if(!ReadLe(file,value)){return false;}oss<<value;break;} 
        case kGufTypeFloat64:
            {double value;if(!ReadLe(file,value)){return false;}oss<<value;break;}
        case kGufTypeArray:
            {uint32_t elem_type=0;
                uint64_t length=0;
                if(!ReadU32(file,elem_type)||!ReadU64(file,length))
                {return false;
                }
                if(length>kMaxArrayElements){//数组元素个数上限，防止损坏的文件让我们空转
                    return false;
                }
                oss<<"[";
                for(uint64_t i=0;i<length;++i)
                {if(i>0){oss<<",";
                }
                std::string elem_str;
                if(!ReadValueAsString(file,elem_type,elem_str))
                {return false;
                }
                oss<<elem_str;
            }
            oss<<"]"
            ;break;
        }
        default:
            return false;
    }
    // 关键的一步：把拼好的文本交给调用者。
    // 之前这里直接 return true，漏了这句，所以所有非字符串类型的
    // 元数据（uint32/float/bool/array…）value_str 全是空串。
    out=oss.str();
    return true;
}
uint64_t ParseAlignment(const std::vector<GgufMetadataKv>& metadata) {//解析元数据中的对齐方式
  uint64_t alignment = kDefaultAlignment;
  for (const auto& kv : metadata) {
    if (kv.key != "general.alignment") {
      continue;
    }
    try {
      size_t parsed = 0;
      alignment = std::stoull(kv.value_str, &parsed);
      if (parsed != kv.value_str.size()) {
        return 0;
      }
    } catch (const std::exception&) {
      return 0;
    }
  }
  if (alignment == 0 || alignment > kMaxAlignment) {
    return 0;
  }
  // 规范只要求是 8 的倍数（常见值是 32），不要求是 2 的幂；
  // 这里如果按"2 的幂"校验，会把 24、40 这类合法文件误判成坏文件。
  if (alignment % 8 != 0) {
    return 0;
  }
  return alignment;
}

bool GgufReader::Load(const std::string& path) {//加载GGUF文件
    std::ifstream file(path,std::ios::binary);
    version=0;
    n_tensors=0;
    n_metadata=0;
    tensors.clear();
    metadata.clear();
    data_offset=0;
    load_error.clear();
    if(!file.is_open()){
        load_error="无法打开文件: "+path;
        return false;
    }
    //magic
    char magic[4];
    if(!file.read(magic,4)||std::memcmp(magic, "GGUF", 4) != 0){
        load_error="错误的文件格式: "+path;
        return false;
    }
    //version
    if(!ReadU32(file,version)){
        load_error="无法读取文件版本: "+path;
        return false;
    }
    // 版本号是一个"范围"而不是一个固定值：v2/v3 的结构一致（v2 把计数字段从 uint32 放宽到 uint64，
    // v3 只加了大端支持），本读取器按 v2/v3 的布局实现。v1 的计数是 uint32，布局不同，不能假装能读。
    if(version<kMinGgufVersion||version>kMaxGgufVersion){
        load_error="不支持的 GGUF 版本: "+std::to_string(version)+
                   "（本读取器支持 v2~v"+std::to_string(kMaxGgufVersion)+
                   "；v1 的计数字段是 uint32，布局不同）";
        return false;
    }
    //n_tensors, n_metadata
    if(!ReadU64(file,n_tensors)||!ReadU64(file,n_metadata)){
        load_error="无法读取张量或元数据数量: "+path;
        return false;
    }
    if(n_tensors>kMaxTensorEntries){
        load_error="张量数量过多: "+std::to_string(n_tensors);
        return false;
    }
    if(n_metadata>kMaxMetadataEntries){
        load_error="元数据数量过多: "+std::to_string(n_metadata);
        return false;
    }
    //metadata
    // 只 reserve 不 resize：resize 已经造出 n_metadata 个空元素，再 push_back 就会变成 2 倍，
    // 前半是空键 —— 这正是之前"张量名重复"误报的根源。
    metadata.reserve(static_cast<size_t>(n_metadata));
    std::unordered_set<std::string> metadata_keys;
    metadata_keys.reserve(static_cast<size_t>(n_metadata)*2+1);
    for(uint64_t i=0;i<n_metadata;++i){
        GgufMetadataKv kv;
        if(!ReadString(file,kv.key)){
            load_error="无法读取元数据键值: "+path;
            return false;
        }
        if(!metadata_keys.insert(kv.key).second){
            load_error="重复的元数据键: "+kv.key;
            return false;
        }
        if(!ReadU32(file,kv.type)){
            load_error="无法读取元数据类型: "+path;
            return false;
        }
        if(!ReadValueAsString(file,kv.type,kv.value_str)){
            load_error="无法读取元数据值: "+path+"（键 "+kv.key+"，类型 "+std::to_string(kv.type)+"）";
            return false;
        }
        metadata.push_back(std::move(kv));
    }
    //tensors
    tensors.reserve(static_cast<size_t>(n_tensors));
    for(uint64_t i=0;i<n_tensors;++i){
        GgufTensorInfo tensor_info;
        if(!ReadString(file,tensor_info.name)){
            load_error="无法读取张量名称: "+path;
            return false;
        }
        // 注意：n_dims 在规范里是 uint32，不是 uint64（GGUF 里唯一一个 32 位的计数）
        uint32_t n_dims=0;
        if(!ReadU32(file,n_dims)){
            load_error="无法读取张量维度数量: "+path;
            return false;
        }
        if(n_dims>kMaxTensorDims){
            load_error="张量维度数量过多: "+std::to_string(n_dims);
            return false;
        }
        if(n_dims==0){
            load_error="张量维度数量为零: "+path;
            return false;
        }
        tensor_info.shape.resize(n_dims);
        for(uint32_t j=0;j<n_dims;++j){
            if(!ReadU64(file,tensor_info.shape[j])){
                load_error="无法读取张量维度大小: "+path;
                return false;
            }
        }
        if(tensor_info.shape[0]==0){
            load_error="张量的第一个维度大小为零: "+path;
            return false;
        }
        if(!ReadU32(file,tensor_info.type)){
            load_error="无法读取张量数据类型: "+path;
            return false;
        }
        if(!ReadU64(file,tensor_info.offset)){
            load_error="无法读取张量数据偏移量: "+path;
            return false;
        }
        tensors.push_back(std::move(tensor_info));
    }
    std::unordered_set<std::string> tensor_names;
    for(const auto& tensor_info:tensors){
        if(!tensor_names.insert(tensor_info.name).second){
            load_error="重复的张量名称: "+tensor_info.name;
            return false;
        }
    }
    //边界检查
    std::streampos current_pos=file.tellg();
    if(current_pos<0){
        load_error="无法获取当前文件位置: "+path;
        return false;
    }
    data_offset=static_cast<uint64_t>(current_pos);
    uint64_t alignment=ParseAlignment(metadata);//对齐值
    if(alignment==0){
        load_error="无效的对齐值";
        return false;
    }
    uint64_t aligned_offset=(data_offset+alignment-1)/alignment*alignment;//空白填充
    data_offset=aligned_offset;
    file.seekg(0,std::ios::end);
    std::streampos end_pos=file.tellg();
    if(end_pos<0||static_cast<uint64_t>(end_pos)<data_offset){
        load_error="文件大小不足: "+path;
        return false;
    }
    uint64_t file_size=static_cast<uint64_t>(end_pos);
    for(const auto& tensor_info:tensors){
        uint64_t tensor_data_size=0;
        if(!TensorDataSize(tensor_info,tensor_data_size)){
            // 常见原因：未知/不支持的量化类型，或者最内层维度不是量化块大小（32/256）的整数倍
            std::string shape_str="[";
            for(size_t d=0;d<tensor_info.shape.size();++d){
                if(d>0)shape_str+=", ";
                shape_str+=std::to_string(tensor_info.shape[d]);
            }
            shape_str+="]";
            load_error="无法计算张量数据大小: "+tensor_info.name+"（类型 "+GgmlTypeName(tensor_info.type)+
                       "，形状 "+shape_str+"）";
            return false;
        }
        if(tensor_data_size==0){
            continue;//空张量，跳过检查
        }

        uint64_t tensor_start_offset=0;
        if(!AddChecked(data_offset,tensor_info.offset,tensor_start_offset)){
            load_error="张量数据偏移量溢出: "+tensor_info.name;
            return false;
        }
        uint64_t tensor_end_offset=0;
        if(!AddChecked(tensor_start_offset,tensor_data_size,tensor_end_offset)){
            load_error="张量数据结束偏移量溢出: "+tensor_info.name;
            return false;
        }
        if(tensor_end_offset>file_size){
            load_error="张量数据超出文件大小: "+tensor_info.name;
            return false;
        }

    }
    return true;
}

//打印函数
void PrintGgufInfo(const GgufReader& reader){
    std::cout<<"=== GGUF文件信息 ===\n";
    std::cout<<"GGUF文件版本: "<<reader.version<<"\n";
    std::cout<<"张量数量: "<<reader.n_tensors<<"\n";
    std::cout<<"元数据数量: "<<reader.n_metadata<<"\n";
    std::cout<<"数据偏移量: "<<reader.data_offset<<"\n";
    std::cout<<"=== 张量信息 ===\n";
    for(const auto& tensor_info:reader.tensors){
        std::cout<<"  名称: "<<tensor_info.name<<"\n";
        std::cout<<"  形状: [";
        for(size_t i=0;i<tensor_info.shape.size();++i){
            if(i>0)std::cout<<", ";
            std::cout<<tensor_info.shape[i];
        }
        std::cout<<"]\n";
        std::cout<<"  数据类型: "<<GgmlTypeName(tensor_info.type)<<"\n";
        std::cout<<"  数据偏移量: "<<tensor_info.offset<<"\n";
    }
    std::cout<<"=== 元数据信息 ===  \n";
    for(const auto& kv:reader.metadata){
        std::cout<<"  键: "<<kv.key<<"\n";
        std::cout<<"  值类型: "<<GgufValueTypeName(kv.type)<<"\n";
        // 元数据的值可能是巨大的数组（比如 tokenizer.ggml.tokens 有 15 万项，
        // 展开成一行有 1.5MB）。终端里刷这种屏没有任何意义，超过阈值就截断，
        // 只保留开头一小段 + 真实长度。
        constexpr size_t kMaxPrintValue = 160;
        if(kv.value_str.size()>kMaxPrintValue){
            std::cout<<"  值: "<<kv.value_str.substr(0,kMaxPrintValue)
                     <<" ...（已截断，完整值 "<<kv.value_str.size()<<" 字节）\n";
        }else{
            std::cout<<"  值: "<<kv.value_str<<"\n";
        }
    }
}
bool GgufTensorDataSize(const GgufTensorInfo& tensor_info,uint64_t& data_size){//计算GGUF张量数据的大小
    return TensorDataSize(tensor_info,data_size);
}

std::vector<uint8_t> ReadGgufTensorRaw(const std::string& path,const GgufTensorInfo& tensor_info,uint64_t data_offset){//读取GGUF张量的原始数据
    std::vector<uint8_t> result;

    uint64_t tensor_data_size=0;
    if(!TensorDataSize(tensor_info,tensor_data_size)){
        return result;
    }
    if(tensor_data_size==0){
        return result;
    }
    std::ifstream file(path,std::ios::binary);
    if(!file.is_open()){
        return result;
    }
    uint64_t tensor_start_offset=0;
    if(!AddChecked(data_offset,tensor_info.offset,tensor_start_offset)){
        return result;
    }
    // 注意：std::numeric_limits<std::streampos> 没有被特化，max() 返回 0（is_specialized == false）。
    // 之前写成 numeric_limits<streampos>::max()，等于"只要偏移量大于 0 就直接返回空"，
    // 于是读张量数据的函数永远是空结果。这里应该用 streamoff 的上限。
    if(tensor_start_offset>static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())){
        return result;
    }
    file.seekg(static_cast<std::streampos>(tensor_start_offset),std::ios::beg);
    if(!file.good()){
        return result;
    }
    result.resize(tensor_data_size);
    if(!file.read(reinterpret_cast<char*>(result.data()),tensor_data_size)){
        result.clear();
        return result;
    }
    if(result.size()!=tensor_data_size){
        result.clear();
        return result;
    }
    return result;
}

bool OpenAndFindMetadataKey(std::ifstream& f,const std::string& path,const std::string& key,uint32_t& out_type){//打开GGUF文件并查找指定的元数据键

    f.open(path,std::ios::binary);
    if(!f.is_open()){
        return false;
    }
    // 文件头是 magic(4) + version(4) + n_tensors(8) + n_metadata(8)。
    // 之前这里从偏移 0 直接读两个 uint32：把 magic "GGUF" 当成了 n_tensors、
    // 把 version 当成了 n_metadata，后面整个元数据区都错位，
    // 所以 GgufGetMetadata* 一个键都查不到。
    char magic[4];
    if(!f.read(magic,4)||std::memcmp(magic,"GGUF",4)!=0){
        return false;
    }
    uint32_t version=0;
    if(!ReadU32(f,version)){
        return false;
    }
    if(version<kMinGgufVersion||version>kMaxGgufVersion){
        return false;
    }
    uint64_t n_tensors=0;
    uint64_t n_metadata=0;
    if(!ReadU64(f,n_tensors)||!ReadU64(f,n_metadata)){
        return false;
    }
    if(n_metadata>kMaxMetadataEntries){
        return false;
    }
    for(uint64_t i=0;i<n_metadata;++i){
        std::string metadata_key;
        if(!ReadString(f,metadata_key)){
            return false;
        }
        uint32_t metadata_type=0;
        if(!ReadU32(f,metadata_type)){
            return false;
        }
        if(metadata_key==key){
            // 命中：此时文件指针正好停在"值的第一个字节"，调用方可以直接接着读
            out_type=metadata_type;
            return true;
        }
        if(!SkipValue(f,metadata_type)){
            return false;
        }
    }
    return false;
}

bool GgufGetMetadataInt(const std::string& path,const std::string& key,int64_t& out){//获取GGUF文件中指定元数据键的整数值
    std::ifstream f;
    uint32_t type=0;
    if(!OpenAndFindMetadataKey(f,path,key,type)){
        return false;
    }
    switch(type){
        case kGufTypeInt8:{
                int8_t value=0;
                if(!ReadLe(f,value)){
                    return false;
                }
                out=value;
                return true;
            }
        case kGufTypeInt16:{
                int16_t value=0;
                if(!ReadLe(f,value)){
                    return false;
                }
                out=value;
                return true;
            }
        case kGufTypeInt32:{
                int32_t value=0;
                if(!ReadLe(f,value)){
                    return false;
                }
                out=value;
                return true;
            }
        case kGufTypeInt64:{
                int64_t value=0;
                if(!ReadLe(f,value)){
                    return false;
                }
                out=value;
                return true;
            }
        case kGufTypeUint8:{
                uint8_t value=0;
                if(!ReadLe(f,value)){
                    return false;
                }
                out=static_cast<int64_t>(value);
                return true;
            }
        case kGufTypeUint16:{
                uint16_t value=0;
                if(!ReadLe(f,value)){
                    return false;
                }
                out=static_cast<int64_t>(value);
                return true;
            }
        case kGufTypeUint32:{
                uint32_t value=0;
                if(!ReadLe(f,value)){
                    return false;
                }
                out=static_cast<int64_t>(value);
                return true;
            }
        case kGufTypeUint64:{
                uint64_t value=0;
                if(!ReadLe(f,value)){
                    return false;
                }
                out=static_cast<int64_t>(value);
                return true;
            }
        default:
            return false;
    }
}
bool GgufGetMetadataFloat(const std::string& path,const std::string& key,double& out){//获取GGUF文件中指定元数据键的浮点值
    std::ifstream f;
    uint32_t type=0;
    if(!OpenAndFindMetadataKey(f,path,key,type)){
        return false;
    }
    switch(type){
        case kGufTypeFloat32:{
                float value=0.0f;
                if(!ReadLe(f,value)){
                    return false;
                }
                out=static_cast<double>(value);
                return true;
            }
        case kGufTypeFloat64:{
                double value=0.0;
                if(!ReadLe(f,value)){
                    return false;
                }
                out=value;
                return true;
            }
        default:
            return false;
    }
}
bool GgufGetMetadataString(const std::string& path,const std::string& key,std::string& out){//获取GGUF文件中指定元数据键的字符串值
    std::ifstream f;
    uint32_t type=0;
    if(!OpenAndFindMetadataKey(f,path,key,type)){
        return false;
    }
    if(type!=kGufTypeString){
        return false;
    }
    if(!ReadString(f,out)){
        return false;
    }
    return true;
}

bool GgufGetMetadataStringArray(const std::string& path,const std::string& key,std::vector<std::string>& out){//获取GGUF文件中指定元数据键的字符串数组值
    std::ifstream f;
    uint32_t type=0;
    if(!OpenAndFindMetadataKey(f,path,key,type)){
        return false;
    }
    if(type!=kGufTypeArray){
        return false;
    }
    uint32_t elem_type=0;
    uint64_t length=0;
    if(!ReadU32(f,elem_type)||!ReadU64(f,length)){
        return false;
    }
    if(elem_type!=kGufTypeString){
        return false;
    }
    if(length>kMaxArrayElements){
        return false;
    }
    out.resize(length);
    for(uint64_t i=0;i<length;++i){
        if(!ReadString(f,out[i])){
            return false;
        }
    }//没用push_back
    return true;
}

bool GgufGetMetadataIntArray(const std::string& path,const std::string& key,std::vector<int64_t>& out){//获取GGUF文件中指定元数据键的整数数组值
    std::ifstream f;
    uint32_t type=0;
    if(!OpenAndFindMetadataKey(f,path,key,type)){
        return false;
    }
    if(type!=kGufTypeArray){
        return false;
    }
    uint32_t elem_type=0;
    uint64_t length=0;
    if(!ReadU32(f,elem_type)||!ReadU64(f,length)){
        return false;
    }
    if(elem_type!=kGufTypeInt32){//只看32位整数类型
        return false;
    }
    if(length>kMaxArrayElements){
        return false;
    }
    out.resize(length);
    for(uint64_t i=0;i<length;++i){
        int32_t value=0;
        if(!ReadLe(f,value)){
            return false;
        }
        out[i]=static_cast<int64_t>(value);
    }
    return true;
}

}

