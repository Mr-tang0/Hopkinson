<template>
  <div class="sample-form-container">
    <div class="sample-form-header">
      <h2>杆参数设置</h2>
      <p>请输入杆详细信息, 带*号为必填项</p>
    </div>

    <form id="hopkinsonForm" ref="formRef" @submit.prevent>
      <div class="sample-form-group">
        <label for="hopkinsonType">杆型号*</label>
        <select id="hopkinsonType" v-model="selectedKey" @change="handleModelChange" :disabled="savingPreset" required>
          <option v-for="(item, key) in hopkinsonList" :key="key" :value="key">{{ key }}</option>
          <option value="Custom">自定义型号</option>
        </select>
      </div>

      <div class="sample-form-group" v-if="selectedKey === 'Custom'">
        <label for="newName" style="color: #4facfe;">新配置名称*</label>
        <input type="text" id="newName" v-model="newName" :disabled="savingPreset" placeholder="保存为新记录的名称" required>
      </div>

      <div class="sample-form-group">
        <label for="rodMode">杆模式*</label>
        <select id="rodMode" v-model="form.Mode" :disabled="!isEditable" required>
          <option value="compression">压杆</option>
          <option value="stretch">拉杆</option>
        </select>
      </div>

      <div class="sample-form-group">
        <label for="rodMaterial">杆材质</label>
        <input type="text" id="rodMaterial" v-model="form.Material" :disabled="!isEditable" placeholder="请输入杆材质">
      </div>

      <div class="sample-form-row">
        <div class="sample-form-group">
          <label for="rodDiameter">截面直径ø (mm)*</label>
          <input type="number" id="rodDiameter" v-model.number="form.Diameter" :disabled="!isEditable" placeholder="请输入截面直径" step="0.01" min="0" required>
        </div>
        <div class="sample-form-group">
          <label for="youngsModulus">Young's模量 (GPa)*</label>
          <input type="number" id="youngsModulus" v-model.number="form.YoungSPa" :disabled="!isEditable" placeholder="请输入Young's模量" step="1" min="0" required>
        </div>
      </div>

      <div class="sample-form-group">
        <label for="soundVelocity">声速 (m/s)*</label>
        <input type="number" id="soundVelocity" v-model.number="form.SoundVelocity" :disabled="!isEditable" placeholder="请输入声速" step="1" min="0" required>
      </div>

      <!-- <div class="sample-form-row">
        <div class="sample-form-group">
          <label for="gageFactor">Gage因子*</label>
          <input type="number" id="gageFactor" v-model.number="form.GageFactor" :disabled="!isEditable" placeholder="请输入Gage因子" step="0.1" min="0" required>
        </div>
        <div class="sample-form-group">
          <label for="excitationVoltage">激励电压 (V)*</label>
          <input type="number" id="excitationVoltage" v-model.number="form.BridgeTensionV" :disabled="!isEditable" placeholder="请输入激励电压" step="0.1" min="0" required>
        </div>
      </div> -->

      <div class="sample-form-row">
        <div class="sample-form-group">
          <label for="incidentCalibrationFactor">入射杆标定系数*</label>
          <input type="number" id="incidentCalibrationFactor" v-model.number="form.IncidentCoefficient" :disabled="!isEditable" placeholder="请输入入射杆标定系数" step="0.000001" min="0" required>
        </div>
        <div class="sample-form-group">
          <label for="transmittedCalibrationFactor">透射杆标定系数*</label>
          <input type="number" id="transmittedCalibrationFactor" v-model.number="form.TransmittedCoefficient" :disabled="!isEditable" placeholder="请输入透射杆标定系数" step="0.000001" min="0" required>
        </div>
      </div>

      <div class="sample-form-group">
        <label class="switch-row">
          <span class="switch-label">启用色散矫正</span>
          <input type="checkbox" class="switch-input" v-model="hasDispersion" :disabled="!isEditable">
          <span class="switch-slider"></span>
        </label>
      </div>

      <div v-if="hasDispersion" class="sample-form-grid">
        <div class="sample-form-group">
          <label for="poissonRatio">杆的泊松比</label>
          <input type="number" id="poissonRatio" v-model.number="form.PoissonRatio" :disabled="!isEditable" placeholder="请输入泊松比" step="0.01" min="0" max="0.5">
        </div>

        <div class="sample-form-row">
          <div class="sample-form-group">
            <label for="incidentGaugeToEndDistance">入射应变片到端面距离(mm)</label>
            <input type="number" id="incidentGaugeToEndDistance" v-model.number="form.IncidentGaugeToEndDistance" :disabled="!isEditable" placeholder="请输入距离" step="0.1" min="0">
          </div>
          <div class="sample-form-group">
            <label for="transmitGaugeToEndDistance">透射应变片到端面距离(mm)</label>
            <input type="number" id="transmitGaugeToEndDistance" v-model.number="form.TransmitGaugeToEndDistance" :disabled="!isEditable" placeholder="请输入距离" step="0.1" min="0">
          </div>
        </div>
        
      </div>

      <div class="sample-button-group">
        <button v-if="selectedKey === 'Custom' || editingPreset" type="button" class="btn btn-save" style="background-image: linear-gradient(135deg, #2f9e6a, #41b883); border-color: transparent;" :disabled="savingPreset" @click="handleFileSave">{{ editingPreset ? '保存修改' : '保存为预设' }}</button>
        <template v-if="!editingPreset && selectedKey !== 'Custom'">
          <button type="button" class="btn btn-cancel" @click="editingPreset = true">编辑预设</button>
          <button type="button" class="btn btn-delete" @click="handleDelete">删除预设</button>
        </template>
        <button v-if="!editingPreset" type="button" class="btn btn-save" :disabled="savingPreset" @click="handleSave">确定应用</button>
        <button type="button" class="btn btn-cancel" :disabled="savingPreset" @click="handleCancel">{{ editingPreset ? '取消编辑' : '取消' }}</button>
      </div>
    </form>
  </div>
</template>

<script setup>
import { reactive, inject, onMounted, ref, computed } from 'vue';
// 导入 Wails 后端方法
import { DeleteBarConfig, LoadConfig, SaveBarConfig } from '../../wailsjs/go/main/App';

const notify = inject('globalNotify');
const emit = defineEmits(['close', 'save']);

const hopkinsonList = ref({}); // 存储配置文件的记录
const selectedKey = ref('Custom'); // 下拉框选中的 key
const newName = ref(''); // 自定义模式下的新 Key 名称
const formRef = ref(null);
const editingPreset = ref(false);
const savingPreset = ref(false);

const defaultForm = {
  Type: 'Custom',
  Mode: 'compression',
  Material: '',
  Diameter: 14.5,
  YoungSPa: 210,
  SoundVelocity: 5190,
  IncidentCoefficient: 1.0,
  TransmittedCoefficient: 1.0,
  EnableDispersionCorrection: false,
  PoissonRatio: 0.33,
  IncidentGaugeToEndDistance: 0,
  TransmitGaugeToEndDistance: 0
};

const form = reactive({ ...defaultForm });

const hasDispersion = computed({
  get: () => form.EnableDispersionCorrection,
  set: (value) => {
    form.EnableDispersionCorrection = value;
  }
});

// 计算属性：控制输入框是否可编辑
const isEditable = computed(() => !savingPreset.value && (selectedKey.value === 'Custom' || editingPreset.value));

// 挂载时加载配置文件
onMounted(async () => {
  try {
    const res = await LoadConfig();
    if (res && res.hopkinsonList) {
      hopkinsonList.value = res.hopkinsonList;
      // 默认选中第一个已有型号，如果没有则选中自定义
      const keys = Object.keys(res.hopkinsonList);
      if (keys.length > 0) {
        selectedKey.value = keys[0];
        handleModelChange();
      }
    }
  } catch (err) {
    console.error("加载配置失败:", err);
  }
});

const resetForm = () => {
  Object.assign(form, defaultForm);
};

// 型号切换逻辑
const handleModelChange = () => {
  editingPreset.value = false;
  if (selectedKey.value === 'Custom') {
    resetForm();
  } else {
    const data = hopkinsonList.value[selectedKey.value];
    // 映射后端数据到表单
    form.Type = selectedKey.value;
    form.Mode = data.Mode;
    form.Material = data.Material;
    form.Diameter = data.Diameter;
    form.YoungSPa = data.YoungSPa;
    form.SoundVelocity = data.SoundVelocity;
    form.IncidentCoefficient = data.IncidentCoefficient;
    form.TransmittedCoefficient = data.TransmittedCoefficient;
    form.EnableDispersionCorrection = !!data.EnableDispersionCorrection;
    form.PoissonRatio = data.PoissonRatio ?? defaultForm.PoissonRatio;
    form.IncidentGaugeToEndDistance = data.IncidentGaugeToEndDistance ?? defaultForm.IncidentGaugeToEndDistance;
    form.TransmitGaugeToEndDistance = data.TransmitGaugeToEndDistance ?? defaultForm.TransmitGaugeToEndDistance;
  }
};

const handleCancel = () => {
  if (editingPreset.value) {
    handleModelChange();
  } else {
    emit('close');
  }
};

// 物理保存到 JSON 文件
const handleFileSave = async () => {
  const isUpdate = editingPreset.value;
  const name = isUpdate ? selectedKey.value : newName.value.trim();
  if (!name) {
    notify?.('请输入新配置的名称', 'warning');
    return;
  }
  if (!isUpdate && (name === 'Custom' || Object.hasOwn(hopkinsonList.value, name))) {
    notify?.('该名称不可用，请输入其他名称', 'warning');
    return;
  }
  if (isUpdate && !formRef.value.reportValidity()) return;

  const preset = { ...form, Type: name };
  savingPreset.value = true;
  try {
    if (!(await SaveBarConfig(name, preset))) {
      notify?.('配置保存失败', 'error');
      return;
    }
    hopkinsonList.value[name] = preset;
    selectedKey.value = name;
    handleModelChange();
    notify?.(isUpdate ? '预设修改已保存' : '配置已保存到本地文件', 'success');
  } catch (err) {
    notify?.('保存失败: ' + err, 'error');
  } finally {
    savingPreset.value = false;
  }
};

// 删除当前预设配置
const handleDelete = async () => {
  if (selectedKey.value === 'Custom') return;

  const deleteKey = selectedKey.value;
  const confirmed = window.confirm(`确定删除预设“${deleteKey}”吗？`);
  if (!confirmed) return;

  try {
    const success = await DeleteBarConfig(deleteKey);
    if (success) {
      if (notify) notify("配置已删除", "success");
      delete hopkinsonList.value[deleteKey];
      const keys = Object.keys(hopkinsonList.value);
      selectedKey.value = keys.length > 0 ? keys[0] : 'Custom';
      handleModelChange();
    }
  } catch (err) {
    if (notify) notify("删除失败: " + err, "error");
  }
};

// 点击“确定”应用到当前内存
const handleSave = async () => {
  try {
    emit('save', { ...form });
    if (notify) notify("参数应用成功", "success");
    emit('close');
  } catch (err) {
    if (notify) notify("应用失败: " + err, "error");
  }
};

</script>

<style scoped>
/* 深靛蓝标题条 + 浅蓝灰表单区 */
.sample-form-container {
  width: 520px;
  max-width: 92vw;
  max-height: 90vh;
  box-sizing: border-box;
  overflow-y: auto;
  background: #ffffff;
  border: 1px solid #d9e2f1;
  border-radius: 8px;
  box-shadow: 0 20px 50px rgba(15, 23, 42, 0.28);
  color: #1e2740;
  text-align: left;
}

.sample-form-header {
  margin: 0 0 16px;
  padding: 14px 22px 13px;
  background: linear-gradient(135deg, #4e69b5, #4facfe);
}

.sample-form-header h2 {
  margin: 0;
  font-size: 14px;
  font-weight: 600;
  letter-spacing: 0.02em;
  color: #ffffff;
}

.sample-form-header p {
  margin: 4px 0 0;
  font-size: 12px;
  color: rgba(255, 255, 255, 0.82);
}

#hopkinsonForm {
  padding: 0 22px 18px;
}

.sample-form-group {
  margin-bottom: 12px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.sample-form-row {
  display: flex;
  gap: 14px;
}

.sample-form-row .sample-form-group {
  flex: 1;
  min-width: 0;
}

.sample-form-grid {
  display: flex;
  flex-direction: column;
}

label {
  font-size: 12px;
  font-weight: 500;
  color: #4d5b78;
}

input, select {
  width: 100%;
  min-width: 0;
  box-sizing: border-box;
  padding: 7px 9px;
  font-family: inherit;
  font-size: 12.5px;
  color: #1e2740;
  background-color: #ffffff;
  border: 1px solid #cfdaea;
  border-radius: 4px;
  transition: border-color 0.15s, box-shadow 0.15s;
}

select {
  padding-right: 26px;
  background-image: url("data:image/svg+xml,%3csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 20 20'%3e%3cpath stroke='%238b98b4' stroke-linecap='round' stroke-linejoin='round' stroke-width='1.6' d='M6 8l4 4 4-4'/%3e%3c/svg%3e");
  background-repeat: no-repeat;
  background-position: right 8px center;
  background-size: 13px 13px;
  appearance: none;
  -webkit-appearance: none;
  cursor: pointer;
}

input:hover, select:hover {
  border-color: #b3c5de;
}

input:focus, select:focus {
  outline: none;
  border-color: #2f8fe0;
  box-shadow: 0 0 0 3px rgba(79, 172, 254, 0.18);
}

input:disabled, select:disabled {
  background-color: #f3f7fd;
  color: #9aa4b2;
  cursor: not-allowed;
  border-color: #e2eaf6;
}

/* 拨动开关 */
.switch-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 8px 0;
  cursor: pointer;
}

.switch-label {
  font-weight: 500;
  color: #4d5b78;
  font-size: 12px;
}

.switch-input {
  display: none;
}

.switch-slider {
  position: relative;
  width: 38px;
  height: 20px;
  background-color: #c9d5e8;
  border-radius: 10px;
  transition: background-color 0.2s;
  flex-shrink: 0;
}

.switch-slider::before {
  content: '';
  position: absolute;
  top: 2px;
  left: 2px;
  width: 16px;
  height: 16px;
  background-color: #ffffff;
  border-radius: 50%;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.25);
  transition: transform 0.2s;
}

.switch-input:checked + .switch-slider {
  background-color: #4facfe;
}

.switch-input:checked + .switch-slider::before {
  transform: translateX(18px);
}

.switch-input:disabled + .switch-slider {
  opacity: 0.5;
  cursor: not-allowed;
}

.sample-button-group {
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 18px;
  padding-top: 14px;
  border-top: 1px solid #e7edf7;
}

.btn {
  padding: 7px 16px;
  font-family: inherit;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.02em;
  border: 1px solid transparent;
  border-radius: 4px;
  cursor: pointer;
  transition: background 0.15s, border-color 0.15s, color 0.15s, box-shadow 0.15s;
}

.btn-save {
  background: linear-gradient(135deg, #4e69b5, #4facfe);
  border-color: transparent;
  color: #ffffff;
  box-shadow: 0 2px 8px rgba(78, 105, 181, 0.28);
}

.btn-save:hover {
  background: linear-gradient(135deg, #3f579c, #2f8fe0);
  box-shadow: 0 4px 12px rgba(78, 105, 181, 0.34);
}

.btn-delete {
  background-color: #ffffff;
  border-color: #e2b4b4;
  color: #b42318;
}

.btn-delete:hover {
  background-color: #fdf2f2;
  border-color: #d99b9b;
}

.btn-cancel {
  background-color: #ffffff;
  border-color: #cfdaea;
  color: #4d5b78;
}

.btn-cancel:hover {
  background-color: #f2f7fe;
  border-color: #b3c5de;
  color: #4e69b5;
}
</style>