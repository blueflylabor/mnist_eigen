#!/bin/sh

# 数据集保存目录
DATA_DIR="data"
mkdir -p "$DATA_DIR"
echo "数据集将保存到: $DATA_DIR"

# 稳定下载地址
BASE_URL="https://ossci-datasets.s3.amazonaws.com/mnist/"

# 文件列表（名称和大小按顺序对应）
FILE_NAMES="
train-images-idx3-ubyte.gz
train-labels-idx1-ubyte.gz
t10k-images-idx3-ubyte.gz
t10k-labels-idx1-ubyte.gz
"

FILE_SIZES="
9912422
28881
1648877
4542
"

# 转换为数组（兼容sh）
set -- $FILE_NAMES
FILES=("$@")
set -- $FILE_SIZES
SIZES=("$@")

# 检查下载工具
if command -v curl >/dev/null 2>&1; then
    DOWNLOAD_CMD="curl -# -f -O --output-dir"
elif command -v wget >/dev/null 2>&1; then
    DOWNLOAD_CMD="wget -q -P"
else
    echo "错误：请先安装curl或wget"
    exit 1
fi

# 循环处理每个文件
for i in 0 1 2 3; do
    file="${FILES[$i]}"
    expected_size="${SIZES[$i]}"
    save_path="${DATA_DIR}/${file}"
    unzipped_file="${save_path%.gz}"

    echo "\n===== 正在处理: $file ====="

    # 跳过已解压的文件
    if [ -f "$unzipped_file" ]; then
        echo "已存在解压文件，跳过: $unzipped_file"
        continue
    fi

    # 下载文件（重试3次）
    if [ ! -f "$save_path" ] || ! {
        if [ "$(uname)" = "Darwin" ]; then
            actual_size=$(stat -f "%z" "$save_path" 2>/dev/null)
        else
            actual_size=$(stat -c "%s" "$save_path" 2>/dev/null)
        fi
        [ "$actual_size" -eq "$expected_size" ]
    }; then
        echo "开始下载（大小: $expected_size 字节）..."
        rm -f "$save_path"

        for retry in 1 2 3; do
            if [ "$DOWNLOAD_CMD" = "curl -# -f -O --output-dir" ]; then
                $DOWNLOAD_CMD "$DATA_DIR" "${BASE_URL}${file}"
            else
                $DOWNLOAD_CMD "$DATA_DIR" "${BASE_URL}${file}"
            fi

            # 校验下载
            if [ "$(uname)" = "Darwin" ]; then
                actual_size=$(stat -f "%z" "$save_path" 2>/dev/null)
            else
                actual_size=$(stat -c "%s" "$save_path" 2>/dev/null)
            fi
            if [ "$actual_size" -eq "$expected_size" ]; then
                echo "下载成功"
                break
            else
                echo "下载失败，重试第 $retry 次..."
                sleep 2
            fi
        done

        # 检查最终是否成功
        if [ "$(uname)" = "Darwin" ]; then
            actual_size=$(stat -f "%z" "$save_path" 2>/dev/null)
        else
            actual_size=$(stat -c "%s" "$save_path" 2>/dev/null)
        fi
        if [ "$actual_size" -ne "$expected_size" ]; then
            echo "错误：$file 下载失败，请手动下载"
            exit 1
        fi
    else
        echo "文件已存在且完整，跳过下载"
    fi

    # 解压
    echo "解压文件..."
    if gunzip -f "$save_path"; then
        echo "解压成功: $unzipped_file"
    else
        echo "错误：解压失败"
        exit 1
    fi
done

echo "\n===== 所有操作完成 ====="
echo "数据集文件："
ls -l "$DATA_DIR" | grep -v ".gz"