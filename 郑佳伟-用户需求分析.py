import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import io

# ==================== 页面配置 ====================

st.set_page_config(
    page_title="郑佳伟-用户需求分析",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ==================== 核心工具函数 ====================

def detect_column_types(df):
    """智能检测列类型"""
    col_types = {}
    for col in df.columns:
        try:
            numeric_series = pd.to_numeric(df[col], errors='coerce')
            if numeric_series.notna().sum() / len(df) > 0.5:
                col_types[col] = 'number'
                continue
        except:
            pass

        try:
            date_series = pd.to_datetime(df[col], errors='coerce')
            if date_series.notna().sum() / len(df) > 0.5:
                col_types[col] = 'date'
                continue
        except:
            pass

        col_types[col] = 'string'
    return col_types


def create_frequency_table(df, column):
    """创建频次统计表"""
    if column not in df.columns:
        return None

    freq = df[column].value_counts().reset_index()
    freq.columns = ['选项', '频数']
    freq['百分比(%)'] = (freq['频数'] / freq['频数'].sum() * 100).round(2)
    freq['累积百分比(%)'] = freq['百分比(%)'].cumsum().round(2)

    total = pd.DataFrame({
        '选项': ['总计'],
        '频数': [freq['频数'].sum()],
        '百分比(%)': [100.0],
        '累积百分比(%)': [100.0]
    })
    return pd.concat([freq, total], ignore_index=True)


def create_pie_chart(df, column, title, top_n=None, color_scale=None):
    """创建饼图"""
    if column not in df.columns:
        return None

    freq = df[column].value_counts()
    if top_n:
        freq = freq.head(top_n)

    if len(freq) == 0:
        return None

    colors = px.colors.qualitative.Set3 if color_scale is None else color_scale

    fig = go.Figure(data=[go.Pie(
        labels=freq.index,
        values=freq.values,
        hole=0.4,
        textinfo='label+percent',
        textposition='outside',
        marker=dict(colors=colors),
        textfont=dict(size=11)
    )])

    total = freq.sum()
    subtitle = f"Top {top_n}，" if top_n else ""

    fig.update_layout(
        title=dict(
            text=f'{title}<br><sup>({subtitle}总计{total}条)</sup>',
            x=0.5,
            font=dict(size=14)
        ),
        showlegend=False,
        height=500,
        template='plotly_white',
        margin=dict(t=80, b=40, l=40, r=40)
    )
    return fig


def create_bar_chart(x_data, y_data, title, x_title, y_title, colors=None, annotations=None):
    """创建柱状图"""
    if not x_data or not y_data:
        return None

    total = sum(y_data) if y_data else 1
    text_labels = [f'{v}条<br>({v / total * 100:.1f}%)' for v in y_data]

    if colors is None:
        colors = ['#F39C12'] * len(x_data)
    elif isinstance(colors, str):
        colors = [colors] * len(x_data)

    fig = go.Figure(data=[go.Bar(
        x=[str(x) for x in x_data],
        y=y_data,
        text=text_labels,
        textposition='outside',
        marker_color=colors,
        marker_line=dict(width=1.5)
    )])

    if annotations:
        for ann in annotations:
            fig.add_annotation(**ann)

    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=16)),
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=500,
        template='plotly_white',
        xaxis=dict(tickangle=-30)
    )
    return fig


# ==================== 用户需求分析模块 ====================

class UserNeedsAnalyzer:
    """用户需求数据分析器"""

    def __init__(self, df):
        self.df = df
        self.total = len(df)
        self.tables = {}
        self.charts = []

    def analyze_all(self):
        """执行全部分析"""
        self._analyze_classification()
        self._analyze_time()
        self._analyze_usage()
        self._analyze_source()
        self._analyze_cycle()
        return self.tables, self.charts

    def _analyze_classification(self):
        """分析一、二、三级分类"""
        levels = [
            ('一级客诉分类', '一级分类'),
            ('二级客诉分类', '二级分类'),
            ('三级客诉分类', '三级分类(Top10)', 10)
        ]

        for col, title, *args in levels:
            if col in self.df.columns:
                top_n = args[0] if args else None
                self.tables[col] = create_frequency_table(self.df, col)

                fig = create_pie_chart(
                    self.df, col, title, top_n,
                    color_scale=px.colors.qualitative.Pastel if '三级' in col else None
                )
                if fig:
                    self.charts.append((f'{col}分布', fig))

    def _analyze_time(self):
        """分析时间趋势"""
        date_cols = [c for c in self.df.columns if '时间' in c or '日期' in c]
        if not date_cols:
            return

        try:
            date_col = date_cols[0]
            df_copy = self.df.copy()
            df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors='coerce')
            df_copy = df_copy.dropna(subset=[date_col])
            df_copy['年月'] = df_copy[date_col].dt.to_period('M').astype(str)
            monthly = df_copy.groupby('年月').size()

            if len(monthly) < 2:
                return

            x_numeric = np.arange(len(monthly))
            z = np.polyfit(x_numeric, monthly.values, 1)
            p = np.poly1d(z)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=monthly.index, y=monthly.values,
                mode='lines+markers', name='月度数量',
                line=dict(color='#8B4789', width=3),
                marker=dict(size=10, color='white', line=dict(color='#8B4789', width=2))
            ))
            fig.add_trace(go.Scatter(
                x=monthly.index, y=p(x_numeric),
                mode='lines', name=f'趋势线（斜率{z[0]:.1f}）',
                line=dict(color='#E74C3C', width=2, dash='dash')
            ))

            max_idx = monthly.values.argmax()
            fig.add_annotation(
                x=monthly.index[max_idx], y=monthly.values[max_idx],
                text=f"峰值: {monthly.values[max_idx]}条<br>{monthly.index[max_idx]}",
                showarrow=True, arrowhead=2, arrowcolor='#E74C3C',
                bgcolor='#FADBD8', bordercolor='#E74C3C', font=dict(size=10)
            )

            fig.update_layout(
                title=dict(text=f'时间趋势分析<br><sup>(月均{monthly.values.mean():.0f}条)</sup>',
                           x=0.5, font=dict(size=16)),
                xaxis_title='月份', yaxis_title='数量（条）',
                height=500, template='plotly_white', xaxis=dict(tickangle=-45),
                legend=dict(x=0.02, y=0.98)
            )
            self.charts.append(('时间趋势', fig))

        except Exception as e:
            st.warning(f"时间趋势分析失败: {e}")

    def _analyze_usage(self):
        """分析使用时长"""
        if '使用时间' not in self.df.columns:
            return

        try:
            usage = pd.to_numeric(self.df['使用时间'], errors='coerce').dropna()

            bins = [-1, 7, 30, 90, 180, 365, 9999]
            labels = ['1周内', '1-30天', '31-90天', '91-180天', '181-365天', '1年以上']
            usage_counts = pd.cut(usage, bins=bins, labels=labels).value_counts().sort_index()

            total = usage_counts.sum()
            within_30d = usage_counts.iloc[:2].sum() / total * 100

            colors = ['#5DADE2', '#E74C3C', '#D35400', '#5DADE2', '#5DADE2', '#5DADE2']

            fig = create_bar_chart(
                x_data=usage_counts.index.tolist(),
                y_data=usage_counts.values.tolist(),
                title=f'使用时长分布<br><sup>({within_30d:.1f}%在1个月内)</sup>',
                x_title='使用时长分段',
                y_title='数量（条）',
                colors=colors
            )

            fig.add_annotation(
                x='1-30天', y=usage_counts.iloc[1], text='高风险',
                showarrow=False, yshift=20, bgcolor='#FADBD8',
                bordercolor='#E74C3C', font=dict(color='#C0392B', size=11)
            )

            self.charts.append(('使用时长分布', fig))

            self.tables['使用时间统计'] = pd.DataFrame({
                '变量': ['使用时间'],
                'N': [usage.notna().sum()],
                '最小值': [usage.min()],
                '最大值': [usage.max()],
                '均值': [usage.mean().round(3)],
                '标准差': [usage.std().round(3)],
                '中位数': [usage.median()]
            })

        except Exception as e:
            st.warning(f"使用时长分析失败: {e}")

    def _analyze_source(self):
        """分析来源分布"""
        source_col = '客诉来源' if '客诉来源' in self.df.columns else ('来源' if '来源' in self.df.columns else None)
        if not source_col:
            return

        source_counts = self.df[source_col].value_counts().head(6)
        total = source_counts.sum()

        fig = create_bar_chart(
            x_data=source_counts.index.tolist(),
            y_data=source_counts.values.tolist(),
            title=f'来源分布<br><sup>(前6类，总计{total}条)</sup>',
            x_title='来源类型',
            y_title='数量（条）'
        )
        self.charts.append(('来源分布', fig))

        # 质量问题分析
        if '三级客诉分类' in self.df.columns and '一级客诉分类' in self.df.columns:
            quality_df = self.df[self.df['一级客诉分类'] == '质量问题']
            if len(quality_df) > 0:
                quality_counts = quality_df['三级客诉分类'].value_counts().head(7)
                total_q = quality_counts.sum()

                fig = go.Figure(data=[go.Bar(
                    y=quality_counts.index.tolist(),
                    x=quality_counts.values.tolist(),
                    orientation='h',
                    text=[f'{v}条<br>({v / total_q * 100:.1f}%)' for v in quality_counts.values],
                    textposition='outside',
                    marker=dict(color=quality_counts.values, colorscale='Reds',
                                line=dict(color='#C0392B', width=1))
                )])
                fig.update_layout(
                    title=dict(text=f'核心问题分布<br><sup>(前7类，总计{total_q}条)</sup>',
                               x=0.5, font=dict(size=16)),
                    xaxis_title='数量（条）', yaxis_title='问题类型（三级分类）',
                    height=500, template='plotly_white', yaxis=dict(autorange="reversed")
                )
                self.charts.append(('核心问题分布', fig))

    def _analyze_cycle(self):
        """分析处理周期"""
        try:
            if '处理周期' in self.df.columns:
                cycle = pd.to_numeric(self.df['处理周期'], errors='coerce').dropna()
            elif '最新跟进日期' in self.df.columns and '最早客诉时间' in self.df.columns:
                df_temp = self.df.copy()
                df_temp['最早'] = pd.to_datetime(df_temp['最早客诉时间'], errors='coerce')
                df_temp['最新'] = pd.to_datetime(df_temp['最新跟进日期'], errors='coerce')
                cycle = (df_temp['最新'] - df_temp['最早']).dt.days.dropna()
            else:
                return

            avg_cycle = cycle.mean()
            bins = [-1, 1, 3, 7, 15, 30, 9999]
            labels = ['1天内', '2-3天', '4-7天', '8-15天', '16-30天', '30天以上']
            cycle_counts = pd.cut(cycle, bins=bins, labels=labels).value_counts().sort_index()
            total = cycle_counts.sum()
            fast_ratio = cycle_counts.iloc[:2].sum() / total * 100

            colors = ['#58D68D', '#58D68D', '#F39C12', '#F39C12', '#E74C3C', '#E74C3C']

            fig = create_bar_chart(
                x_data=cycle_counts.index.tolist(),
                y_data=cycle_counts.values.tolist(),
                title=f'处理周期分布<br><sup>(平均{avg_cycle:.1f}天)</sup>',
                x_title='处理周期分段',
                y_title='数量（条）',
                colors=colors
            )

            fig.add_annotation(
                x='1天内', y=cycle_counts.iloc[0], text=f'快速处理<br>({fast_ratio:.1f}%)',
                showarrow=False, yshift=25, bgcolor='#D5F4E6',
                bordercolor='#58D68D', font=dict(color='#27AE60', size=10)
            )

            self.charts.append(('处理周期', fig))

        except Exception as e:
            st.warning(f"处理周期分析失败: {e}")


# ==================== 主程序 ====================

def main():
    st.markdown('<p class="main-header">郑佳伟-用户需求分析</p>', unsafe_allow_html=True)

    # 侧边栏
    with st.sidebar:
        st.header("📁 数据上传")
        uploaded_file = st.file_uploader("选择Excel文件", type=['xlsx', 'xls', 'csv'])

        if uploaded_file:
            st.success(f"✅ 已上传：{uploaded_file.name}")

    # 主内容
    if uploaded_file:
        try:
            df = pd.read_excel(uploaded_file) if not uploaded_file.name.endswith('.csv') else pd.read_csv(uploaded_file)

            # 基本信息
            col1, col2, col3 = st.columns(3)
            col1.metric("总记录数", len(df))
            col2.metric("字段数", len(df.columns))
            col3.metric("文件大小", f"{uploaded_file.size / 1024:.1f} KB")

            st.info("📋 当前模式：用户需求分析 - 一、二、三级分类全维度分析")

            analyzer = UserNeedsAnalyzer(df)
            tables, charts = analyzer.analyze_all()

            tab1, tab2, tab3 = st.tabs(["📋 统计表格", "📈 可视化图表", "🔍 原始数据与导出"])

            with tab1:
                st.subheader("📊 分类统计表")

                for level in ['一级客诉分类', '二级客诉分类', '三级客诉分类']:
                    if level in tables:
                        with st.expander(f"📊 {level}统计表", expanded=True):
                            st.dataframe(tables[level], use_container_width=True)
                            csv = tables[level].to_csv(index=False).encode('utf-8-sig')
                            st.download_button(f"⬇️ 下载{level}表", csv, f"{level}统计.csv", "text/csv")

                other_tables = {k: v for k, v in tables.items()
                                if k not in ['一级客诉分类', '二级客诉分类', '三级客诉分类']}
                if other_tables:
                    st.subheader("📈 其他统计")
                    for name, table in other_tables.items():
                        with st.expander(f"{name}表", expanded=False):
                            st.dataframe(table, use_container_width=True)

            with tab2:
                st.subheader("📈 可视化分析图表")

                # 图表按顺序一个一个显示，不并排
                for name, fig in charts:
                    with st.container():
                        st.markdown(f"**{name}**")
                        st.plotly_chart(fig, use_container_width=True, key=name)
                        st.markdown("---")  # 分隔线

            with tab3:
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.subheader("📋 原始数据")
                    st.dataframe(df, use_container_width=True, height=500)

                with col2:
                    st.subheader("💾 导出报告")

                    excel_buffer = io.BytesIO()
                    with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                        df.to_excel(writer, index=False, sheet_name='原始数据')
                        for name, table in tables.items():
                            if table is not None:
                                table.to_excel(writer, index=False, sheet_name=name[:31])

                    st.download_button(
                        "📥 下载完整分析报告(Excel)",
                        excel_buffer.getvalue(),
                        "用户需求分析报告.xlsx",
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )

                    st.markdown("---")
                    st.markdown("**报告包含：**")
                    st.markdown("- 原始数据")
                    for name in tables.keys():
                        st.markdown(f"- {name}统计表")

        except Exception as e:
            st.error(f"❌ 处理失败：{str(e)}")
            st.exception(e)

    else:
        st.markdown("""
        ### 👋 欢迎使用 郑佳伟-用户需求分析系统

        **功能特点：**

        - ✅ 一级/二级/三级分类统计表（频次、百分比、累积百分比）
        - ✅ 三个层级饼图可视化
        - ✅ 时间趋势分析（带趋势线、峰值标注）
        - ✅ 使用时长分布（带高风险区间标注）
        - ✅ 来源分布分析
        - ✅ 核心问题分布（横向条形图）
        - ✅ 处理周期分析（带快速处理占比）
        - ✅ 一键导出完整Excel报告
        """)

        st.subheader("🎯 下载示例数据测试")
        sample = pd.DataFrame({
            '产品线': ['充气泵'] * 100,
            '最早客诉时间': pd.date_range('2025-01-01', periods=100, freq='3D'),
            '使用时间': np.random.choice([5, 15, 45, 120, 200], 100),
            '客诉来源': np.random.choice(['AmazonSC', 'Walmart', '其他'], 100, p=[0.9, 0.08, 0.02]),
            '一级客诉分类': np.random.choice(['质量问题', '拍多', '产品体验', '物流体验'], 100,
                                             p=[0.31, 0.31, 0.27, 0.11]),
            '二级客诉分类': np.random.choice(['充电异常', '充气慢', '噪音大', '过程体验不佳'], 100),
            '三级客诉分类': np.random.choice(['无法启动', '无法开机', '充不进', '漏气', '过热'], 100)
        })
        buffer = io.BytesIO()
        sample.to_excel(buffer, index=False)
        st.download_button("⬇️ 下载示例数据", buffer.getvalue(), "示例数据.xlsx")


if __name__ == "__main__":
    main()