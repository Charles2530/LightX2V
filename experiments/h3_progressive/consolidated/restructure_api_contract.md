# 同文整理 API 合同

本任务补 `feishu.sh` 缺少的删除能力，认证、文档解析和请求仍调用现有 `FeishuClient`、`read_config`、`read_document`。最终稿上传仍用原 `upload` CLI；此脚本不替代上传，不修改 initial。

已核对的官方来源：

- [官方 Python SDK request](https://github.com/larksuite/oapi-sdk-python/blob/v2_main/lark_oapi/api/docx/v1/model/batch_delete_document_block_children_request.py)：HTTP 方法为 `DELETE`；路径 `/open-apis/docx/v1/documents/:document_id/blocks/:block_id/children/batch_delete`，query 含 `document_revision_id`、`client_token`。
- [官方 Python SDK body](https://github.com/larksuite/oapi-sdk-python/blob/v2_main/lark_oapi/api/docx/v1/model/batch_delete_document_block_children_request_body.py)：body 为整数 `start_index`、`end_index`。
- [官方 Go SDK](https://github.com/larksuite/oapi-sdk-go/blob/v3_main/service/docx/v1/model.go)，`BatchDeleteDocumentBlockChildrenReqBodyBuilder` / `BatchDeleteDocumentBlockChildrenReqBuilder`：区间左闭右开，`start_index < end_index`，示例 `[0,1)`；`client_token` 用于幂等，响应提供删除后的 `document_revision_id`。父块不能借此接口删除表格行列、分栏列或清空部分容器子块；本任务只删 document root 下完整旧子树。

官方网页是动态外壳，未从该页获得可检查的最大删除数量；SDK也未列上限。默认每次删除一个 root（官方例子 `[0,1)`），不臆造 50/100 个上限。`--batch-size` 允许调用者在确认当前 API 可接受范围后明确指定。

`~/initial/docs/DECISIONS.md` 与 `tools/feishu/README.md` 已记录真实验证：`document_revision_id` 不能阻止旧版本写入。脚本传当前版本，仍以每批删前/删后的完整 root ID 序列为核验；它不是并发锁，需同一文档串行编辑。任何未知新块、旧 prefix 变化、媒体缺 token、未完成上传都会拒绝删除。

## 执行顺序

1. 阶段 5 全部完成并把三处待回填补齐后，读取目标的完整 `--blocks` 结果，保存为新 baseline（旧 v405 映射只作参考）。
2. 使用原 `feishu.sh upload` 上传最终主题报告和代表视频，保留成功 receipt。收到 pending/失败先读回，再原进度续传。
3. 运行下面的 `--plan`，确认输出的剩余旧 root 数和新媒体数。脚本核当前 root 必须恰好等于 baseline 旧 root 加该次上传的新 root；不接受不属于此二者的附加内容。
4. 同文无其他写入时运行 `--apply`。每次从旧 prefix 尾部删除，先记录具体块 ID、索引、幂等标识和预期前后 root，收到成功后读回核验。中断或响应不确定先用同一 output 的 `--plan` 读回，确认前态或后态，再续跑，不能换 journal。
5. 最终 root 必须只剩新报告 root，全部新媒体 token 完整，并保存最终 readback/result。此时才可声称旧文整理完成。

```bash
source ~/initial/proxy.sh
/root/initial/tools/feishu/.venv/bin/python experiments/h3_progressive/consolidated/restructure.py --plan --baseline experiments/h3_progressive/consolidated/before_final_upload.json --upload-result experiments/h3_progressive/consolidated/upload_result.json
/root/initial/tools/feishu/.venv/bin/python experiments/h3_progressive/consolidated/restructure.py --apply --baseline experiments/h3_progressive/consolidated/before_final_upload.json --upload-result experiments/h3_progressive/consolidated/upload_result.json
```

本地 helper/静态验证不等于真实远程删除验证；本脚本准备阶段未执行任何远程写操作。

## 实际执行结果

最终返回 succeeded，文档版本 500。先单根删除 53 次，再用同 journal 读回恢复，实际 API 接受每批 10 个；总计 76 批删除旧 283 根。最终只剩 79 个新根块、590 个子块，15 视频及 3 图片 token 完整，正文关键结果读回匹配。这是本次范围的实测接受，不推断 API 最大批量。
