<template>
  <div class="message-manager">
    <transition-group name="msg-list">
      <div 
        v-for="item in msgList" 
        :key="item.id" 
        :class="['msg-box', item.type]"
      >
        <span class="msg-icon">{{ getIcon(item.type) }}</span>
        <span class="msg-text">{{ item.content }}</span>
      </div>
    </transition-group>
  </div>
</template>

<script setup>
import { ref } from 'vue'

// 响应式消息队列
const msgList = ref([])
let count = 0

// 添加消息的方法
const addMessage = (content, type = 'info', duration = 3000) => {
  const id = count++
  const newItem = { id, content, type }
  
  // 从顶部插入
  msgList.value.unshift(newItem)

  // 自动移除
  setTimeout(() => {
    msgList.value = msgList.value.filter(m => m.id !== id)
  }, duration)
}

// 图标映射
const getIcon = (type) => {
  const icons = { success: '●', error: '●', warning: '●', info: '●' }
  return icons[type] || icons.info
}

// 【关键】必须暴露给父组件调用
defineExpose({ addMessage })
</script>

<style scoped>
.message-manager {
  position: fixed;
  top: 58px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 9999;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  pointer-events: none;
}

.msg-box {
  pointer-events: auto;
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 260px;
  max-width: 520px;
  padding: 9px 14px;
  box-sizing: border-box;
  background: #232c49;
  color: #e6ecf9;
  border: 1px solid #39426b;
  border-left: 3px solid #4facfe;
  border-radius: 4px;
  box-shadow: 0 8px 22px rgba(23, 31, 56, 0.35);
  font-weight: 500;
}

/* 不同类型颜色 */
.msg-box.success {
  border-left-color: #41b883;
  box-shadow: 0 8px 22px rgba(23, 31, 56, 0.35), 0 0 10px rgba(65, 184, 131, 0.25);
}
.msg-box.error {
  border-left-color: #ff6b6b;
  box-shadow: 0 8px 22px rgba(23, 31, 56, 0.35), 0 0 10px rgba(255, 107, 107, 0.25);
}
.msg-box.warning {
  border-left-color: #f6c343;
  box-shadow: 0 8px 22px rgba(23, 31, 56, 0.35), 0 0 10px rgba(246, 195, 67, 0.25);
}

.msg-icon {
  flex-shrink: 0;
  font-size: 9px;
  line-height: 1;
  color: #4facfe;
}

.msg-box.success .msg-icon { color: #41b883; }
.msg-box.error .msg-icon { color: #ff6b6b; }
.msg-box.warning .msg-icon { color: #f6c343; }

.msg-text {
  font-size: 12.5px;
  line-height: 1.5;
  text-align: left;
}

/* 动画效果 */
.msg-list-enter-active, .msg-list-leave-active {
  transition: all 0.3s ease;
}
.msg-list-enter-from {
  opacity: 0;
  transform: translateY(-30px);
}
.msg-list-leave-to {
  opacity: 0;
  transform: scale(0.9);
}
</style>