#!/bin/bash

# NOTE(hlim): `ROOT_DIR` should be equal to `args.root_dir` in `test.py`
ROOT_DIR="../datasets"

mkdir -p "$ROOT_DIR"

# 状态文件用于记录已完成的下载
STATE_FILE="$ROOT_DIR/.download_state"
touch "$STATE_FILE"

# NOTE(hlim): `DATASET_NAME` should be equal to the directory name in
# the member variable `self._C.data.root` in `config/*_config.py

# 下载函数，支持断点续传和状态跟踪
download_dataset() {
    local DATASET_NAME=$1
    local URL=$2
    local MAX_RETRIES=10
    local RETRY_COUNT=0
    
    # 检查是否已经完成下载和解压
    if grep -q "^${DATASET_NAME}$" "$STATE_FILE"; then
        echo "✓ $DATASET_NAME 已经下载完成，跳过"
        return 0
    fi
    
    echo "开始下载 $DATASET_NAME..."
    
    # 循环重试直到成功
    while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
        # 使用 -c 参数支持断点续传，-t 设置重试次数
        if wget -c -t 5 --timeout=30 -O "$ROOT_DIR/$DATASET_NAME.zip" "$URL"; then
            echo "✓ $DATASET_NAME 下载成功"
            
            # 解压文件
            echo "正在解压 $DATASET_NAME..."
            if unzip -o "$ROOT_DIR/$DATASET_NAME.zip" -d "$ROOT_DIR"; then
                echo "✓ $DATASET_NAME 解压成功"
                
                # 删除zip文件
                rm "$ROOT_DIR/$DATASET_NAME.zip"
                
                # 记录完成状态
                echo "$DATASET_NAME" >> "$STATE_FILE"
                echo "✓ $DATASET_NAME 处理完成"
                return 0
            else
                echo "✗ $DATASET_NAME 解压失败，重试中..."
                RETRY_COUNT=$((RETRY_COUNT + 1))
            fi
        else
            echo "✗ $DATASET_NAME 下载失败，重试 $((RETRY_COUNT + 1))/$MAX_RETRIES..."
            RETRY_COUNT=$((RETRY_COUNT + 1))
            sleep 5
        fi
    done
    
    echo "✗ $DATASET_NAME 下载失败，已达到最大重试次数"
    return 1
}

# # 3DMatch
# download_dataset "ThreeDMatch" "https://www.dropbox.com/scl/fi/4xq1a7nfoz9a7juh5aa70/ThreeDMatch.zip?rlkey=2dck3huy0eno2od7u4jwvni4n&st=035hiakw&dl=1"

# # TIERS
# download_dataset "tiers_indoor" "https://www.dropbox.com/scl/fi/5nwj9322c1udqjksmxnw7/tiers_indoor.zip?rlkey=3ye4k5jensmutvnvdb7ogrzx1&st=n30vbr0q&dl=1"

# KITTI
download_dataset "kitti" "https://www.dropbox.com/scl/fi/w4odsfngu5q961k5m5mg5/kitti.zip?rlkey=snhfdwapxcsc252m9me1kzppl&st=jeohoe7g&dl=1"

# # WOD
# download_dataset "WOD" "https://www.dropbox.com/scl/fi/45lzbcb5xndt93ot7pn05/WOD.zip?rlkey=rntndreq6eif0rokegyh25vmm&st=6onhudk8&dl=1"

# KAIST
download_dataset "helipr_kaist05" "https://www.dropbox.com/scl/fi/80h04267u0uo96gvyl6r9/helipr_kaist05.zip?rlkey=75lkovmdx6n2ofeymkvr0zq8q&st=4irxe4dw&dl=1"

# # MIT
# download_dataset "kimera-multi" "https://www.dropbox.com/scl/fi/89cnbk3txywm06pg81tn5/kimera-multi.zip?rlkey=fanne42csa69lf96bpmvc0chi&st=30z8hdn3&dl=1"

# # ETH
# download_dataset "ETH" "https://www.dropbox.com/scl/fi/k3uj3h8hf9b76ymp7nebi/ETH.zip?rlkey=11hg1owj5veaymh5wpu9wfvtj&st=wbyaae3i&dl=1"

# # Oxford
# download_dataset "newer-college" "https://www.dropbox.com/scl/fi/lrzmlpsu6hlt834w1lgl9/newer-college.zip?rlkey=sn24v0oxi29xzbhfajb13wxad&st=mnttgb31&dl=1"

echo ""
echo "=========================================="
echo "所有数据集下载完成！"
echo "=========================================="
