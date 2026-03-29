# DeepSeek AI Home Assistant Integration

这是一个基于智谱AI组件架构的DeepSeek AI Home Assistant集成组件。

## 功能特性

1. **支持自定义API URL** - 可以设置DeepSeek API的URL
2. **支持API密钥配置** - 需要DeepSeek API密钥
3. **支持模型选择** - 支持DeepSeek Chat、DeepSeek Coder等模型
4. **动态提示词修改** - 组件初始化后可以修改模型提示词，无需重启生效
5. **设备控制能力** - 支持通过对话控制Home Assistant设备
6. **无TTS/STT功能** - 专注于对话代理功能

## 安装方法

### 方法一：手动安装
1. 将 `custom_components/deepseek` 文件夹复制到你的Home Assistant的 `custom_components` 目录
2. 重启Home Assistant
3. 在集成页面搜索 "DeepSeek AI" 并添加

### 方法二：通过HACS安装（如果支持）
1. 在HACS中添加自定义仓库
2. 搜索并安装DeepSeek AI集成

## 配置步骤

1. 在Home Assistant中进入"配置" -> "设备与服务" -> "集成"
2. 点击"添加集成"，搜索"DeepSeek AI"
3. 输入以下信息：
   - **API密钥**: 从 https://platform.deepseek.com/api_keys 获取
   - **API URL** (可选): 默认为 `https://api.deepseek.com/chat/completions`
4. 点击"提交"完成配置

## 配置选项

### 推荐模式
- 使用推荐的模型参数设置
- 可以自定义系统提示词

### 高级模式
- **模型选择**: deepseek-chat, deepseek-coder, deepseek-reasoner
- **温度 (Temperature)**: 控制输出的随机性 (0-2)
- **Top P**: 核采样参数 (0-1)
- **Top K**: 限制词汇表大小
- **最大令牌数**: 限制响应长度
- **最大历史消息数**: 控制对话历史长度

## 使用方法

1. 配置完成后，会在Home Assistant中创建一个"DeepSeek对话助手"实体
2. 可以通过以下方式使用：
   - 在对话界面与DeepSeek AI对话
   - 通过自动化调用
   - 通过服务调用

## API参数说明

### 支持的模型
- `deepseek-chat`: DeepSeek通用聊天模型（推荐）
- `deepseek-coder`: DeepSeek代码生成模型
- `deepseek-reasoner`: DeepSeek推理模型

### 推荐参数
- 温度: 0.7
- Top P: 0.95
- Top K: 50
- 最大令牌数: 2048
- 最大历史消息数: 30

## 故障排除

### 常见问题

1. **API密钥无效**
   - 检查API密钥是否正确
   - 确保API密钥有足够的额度

2. **无法连接到DeepSeek服务**
   - 检查网络连接
   - 检查API URL是否正确
   - 尝试使用默认API URL

3. **响应速度慢**
   - 检查网络连接
   - 减少最大令牌数
   - 减少历史消息数

### 日志查看
在Home Assistant配置文件中添加以下配置查看详细日志：
```yaml
logger:
  default: info
  logs:
    custom_components.deepseek: debug
```

## 开发说明

### 文件结构
```
custom_components/deepseek/
├── __init__.py          # 主初始化文件
├── manifest.json        # 组件清单
├── const.py            # 常量定义
├── config_flow.py      # 配置流程
├── entity.py           # 实体基类
├── conversation.py     # 对话实体
├── strings.json        # 翻译字符串
└── translations/       # 翻译文件目录
```

### 基于智谱AI的改进
- 移除了TTS和STT功能
- 简化了实体结构
- 优化了API调用参数
- 支持DeepSeek特定的API参数

## 许可证

MIT License

## 支持

如有问题，请在GitHub仓库中提交Issue。