from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import os
from dotenv import load_dotenv
from tavily import TavilyClient

# 加载环境变量
load_dotenv()

app = Flask(__name__)
CORS(app)

# 配置API Key
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")  # 新增Tavily Key
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"

# 初始化Tavily客户端
tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

# 核心AI搜索接口
@app.route('/ai-search', methods=['POST'])
def ai_search():
    try:
        # 1. 获取前端传入的搜索问题
        data = request.get_json()
        query = data.get("query", "").strip()
        
        if not query:
            return jsonify({
                "answer": "",
                "sources": [],
                "error": "请输入有效的搜索问题"
            }), 400
        
        # 2. 调用Tavily API获取真实搜索结果（关键步骤）
        search_results = tavily_client.search(
            query=query,
            search_depth="basic",  # 基础搜索，免费额度够用
            max_results=5  # 返回5条结果
        )
        
        # 提取搜索结果中的关键信息
        search_context = []
        sources = []
        for result in search_results["results"]:
            # 构造来源信息（真实URL）
            source = {
                "title": result["title"],
                "url": result["url"],
                "content": result["content"][:200]  # 截取前200字
            }
            sources.append(source)
            # 构造给DeepSeek的上下文
            search_context.append(f"标题：{result['title']}\n内容：{result['content']}\nURL：{result['url']}")
        
        # 3. 构造DeepSeek API的请求体（基于真实搜索结果总结）
        messages = [
            {
                "role": "system",
                "content": """你是一个AI搜索助手，基于给定的搜索结果，总结出清晰、准确的回答，回答要简洁易懂（不超过500字）。"""
            },
            {
                "role": "user",
                "content": f"""用户问题：{query}
搜索结果：
{chr(10).join(search_context)}
请基于以上搜索结果回答用户问题，不要编造信息。"""
            }
        ]
        
        # 4. 调用DeepSeek API生成回答
        payload = {
            "model": "deepseek-chat",
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 1000,
            "stream": False
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {DEEPSEEK_API_KEY}"
        }
        response = requests.post(DEEPSEEK_API_URL, headers=headers, json=payload, timeout=30)
        
        if not response.ok:
            return jsonify({
                "answer": "",
                "sources": [],
                "error": f"DeepSeek API调用失败：{response.status_code}"
            }), 500
        
        # 5. 解析回答
        deepseek_data = response.json()
        answer = deepseek_data["choices"][0]["message"]["content"].strip() or "暂无有效回答"
        
        # 6. 返回真实结果给前端
        return jsonify({
            "answer": answer,
            "sources": sources
        })
    
    except Exception as e:
        return jsonify({
            "answer": "",
            "sources": [],
            "error": f"服务器内部错误：{str(e)}"
        }), 500

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5001, debug=True)