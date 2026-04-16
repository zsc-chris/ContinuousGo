import sys
import numpy as np
import math
from PySide6.QtWidgets import *
from PySide6.QtCore import *
from PySide6.QtGui import *
from dataclasses import dataclass
from typing import List, Tuple, Set, Optional, Dict
import time
import copy
import heapq
import json
import struct

@dataclass(frozen=True) # Ensure hashable and immutable for use in sets and dicts
class Stone:
	"""棋子类"""
	color: str  # 'black' 或 'white'
	x: float  # x坐标 [0, 19]
	y: float  # y坐标 [0, 19]
	move_number: int = 0  # 落子顺序号（0表示未设置）
	
	def pos(self) -> Tuple[float, float]:
		return (self.x, self.y)
	
	def distance_to(self, other: 'Stone') -> float:
		"""计算两个棋子之间的距离"""
		return math.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)
	
	def distance_to_point(self, point: Tuple[float, float]) -> float:
		"""计算棋子到点的距离"""
		x, y = point
		return math.sqrt((self.x - x)**2 + (self.y - y)**2)

class ContinuousGoBoard:
	"""连续围棋棋盘逻辑"""
	def __init__(self, parent=None, board_size=18.0, colors=["black", "white"], colors_translate=["黑", "白"], resolution=50): # 19路棋盘实际为18单位长度. colors参数用于扩展颜色
		self.parent = parent
		self.board_size = board_size
		self.stones: dict[str, List[Stone]] = {color:[] for color in colors}  # 存储各颜色的棋子
		self.resolution = resolution  # 用于显示和计算的分辨率
		self.territory: Optional[np.ndarray] = None  # 势力范围，0: 黑, 1: 白, ... 其他颜色依次类推
		self.territory_override: Optional[np.ndarray] = None  # 手动覆盖的领地。为了直接从自动计算的领地开始修改，这里是差值。
		self.colors=colors
		self.colors_translate=colors_translate
		self.current_player = 0  # 默认第一个颜色先行
		self.last_move_time = 0
		self.history: List[Dict[str, List[Stone]]] = []
		self.last_cycle_board_state: Optional[Dict[str, List[Stone]]] = None  # For ko rule. Only for two-color games.
		self.all_stones_queue: List[Stone] = []  # 记录所有棋子（包括被吃掉的）的队列
		self.captured_stones: List[Stone] = []  # 记录被吃掉的棋子
		self.move_count = 0  # 记录当前落子数
		
	def all_stones(self) -> List[Stone]:
		"""返回所有棋子"""
		all_stones = []
		for color_stones in self.stones.values():
			all_stones.extend(color_stones)
		return all_stones
	
	def is_valid_move(self, x: float, y: float, color: str, check_superposition_only: bool = False,check_ko: bool = True) -> Tuple[bool, str]:
		"""检查落子是否合法"""
		# 检查是否在棋盘内
		if x < 0 or x > self.board_size or y < 0 or y > self.board_size:
			return False, "超出棋盘范围"
		
		# 检查是否与已有棋子重叠（距离小于1）
		for stone in self.all_stones():
			if stone.distance_to_point((x, y)) < 1.0:
				return False, "与已有棋子重叠"
		
		if check_superposition_only:
			return True, ""
		
		# 创建临时棋子检查
		new_stone = Stone(color, x, y)
		
		# 临时放置棋子以检查
		self_stones_backup = {color:self.stones[color].copy() for color in self.colors}  # 备份当前棋子状态
		self_captured_stones_backup = self.captured_stones.copy()  # 备份当前被吃棋子状态
		self.stones[color].append(new_stone)
		
		# 检查并移除被提的对方棋子
		self.check_captures(new_stone)
		
		# 检查是否自杀（放置后自己的组没有气）
		my_group = self.get_connected_group(new_stone, self.stones[color])
		if not self.has_liberties(my_group):
			# 移除临时棋子
			self.stones = self_stones_backup  # 恢复棋子状态
			self.captured_stones = self_captured_stones_backup  # 恢复被吃棋子状态
			return False, "自杀手（无气）"
		
		# 检查打劫规则（对于n人游戏，恢复到n-1步前的状态为打劫）
		if check_ko and self.last_cycle_board_state is not None:
			# 无需复制，不涉及改变历史及当前状态，直接比较当前状态和上一步状态

			# 检查是否与上n-1步局面相同（考虑打劫）
			if self._board_states_similar(self.stones, self.last_cycle_board_state, new_stone):
				# 移除临时棋子
				self.stones = self_stones_backup  # 恢复棋子状态
				self.captured_stones = self_captured_stones_backup  # 恢复被吃棋子状态
				return False, "打劫(Ko)"
		
		# 移除临时棋子
		self.stones = self_stones_backup  # 恢复棋子状态
		self.captured_stones = self_captured_stones_backup  # 恢复被吃棋子状态
		
		return True, ""
	
	def place_stone(self, x: float, y: float, color: str = None) -> bool:
		"""放置棋子"""
		if color is None:
			color = self.colors[self.current_player]
			
		valid, msg = self.is_valid_move(x, y, color)
		if not valid:
			msg = QMessageBox(self.parent).critical(self.parent, "非法落子", msg, QMessageBox.Ok)
			# print(f"非法落子: {msg}")
			return False
		
		# 记录历史
		self.history.append({color:self.stones[color].copy() for color in self.colors}) # 浅拷贝节约内存
		
		# 更新上n-1步状态（用于打劫检查）
		self.last_cycle_board_state = self.history[-(len(self.colors)-1)]
		
		# 放置棋子
		self.move_count += 1
		stone = Stone(color, x, y, self.move_count)
		self.stones[color].append(stone)
		self.all_stones_queue.append(stone)
		
		# 检查提子
		self.check_captures(stone)
		
		# 切换玩家
		self.current_player = (self.current_player + 1) % len(self.colors)
		self.last_move_time = time.time()
		return True
	
	def check_captures(self, last_stone: Stone):
		"""检查是否有棋子被提掉"""
		# 检查对方的棋子
		for opponent_color in self.colors:
			if opponent_color == last_stone.color:
				continue
			opponent_stones = self.stones[opponent_color]
			
			# 找出所有没有气的连通块并移除
			checked = set()
			for stone in opponent_stones.copy():
				if stone in checked:
					continue
				
				group = self.get_connected_group(stone, opponent_stones)
				checked.update(group)
				
				if not self.has_liberties(group):
					# 移除这个组
					for s in group:
						if s in opponent_stones:
							opponent_stones.remove(s)
							self.captured_stones.append(s)  # 记录被吃掉的棋子
	
	def get_connected_group(self, stone: Stone, stones: List[Stone]) -> List[Stone]:
		"""获取与给定棋子相连的连通块"""
		if stone not in stones:
			return []
		
		visited = set()
		group = []
		stack = [stone]
		
		while stack:
			current = stack.pop()
			if current in visited:
				continue
			visited.add(current)
			group.append(current)
			
			# 寻找所有相连的棋子（距离小于sqrt(2)，即对角线相邻）
			for s in stones:
				if s not in visited:
					dist = current.distance_to(s)
					if 1.0 <= dist < math.sqrt(2):
						stack.append(s)
		
		return group
	
	def has_liberties(self, group: List[Stone]) -> bool:
		"""检查连通块是否有气"""
		# 检查group周围的相邻点是否有空位
		for stone in group:
			# 螺旋搜索
			step = 0.02
			for radius in np.arange(1, math.sqrt(2), step):
				# 在半径为radius的圆上采样点
				num_samples = int(2 * math.pi * radius / step) + 1
				for i in range(num_samples):
					angle = 2 * math.pi * i / num_samples
					test_x = stone.x + radius * math.cos(angle)
					test_y = stone.y + radius * math.sin(angle)
					
					if 0 <= test_x <= self.board_size and 0 <= test_y <= self.board_size:
						if self.is_valid_move(test_x, test_y, stone.color, check_superposition_only=True)[0]:
							return True
		
		return False
	
	def calculate_territory(self) -> np.ndarray:
		"""计算势力范围"""
		grid_size = self.board_size / self.resolution
		self.territory = np.zeros((self.resolution, self.resolution), dtype=int)  # 0: 黑, 1: 白, ... 其他颜色依次类推。不考虑距离相等或双活的情况，前者可忽略不计，后者按照以下算法已经实现平分。
		
		for i in range(self.resolution):
			for j in range(self.resolution):
				# 网格中心点坐标d
				x = (i + 0.5) * grid_size
				y = (j + 0.5) * grid_size
				
				# 计算到最近子的距离
				min_dist = {color: float('inf') for color in self.colors}
				
				for color in self.colors:
					for stone in self.stones[color]:
						dist = stone.distance_to_point((x, y))
						min_dist[color] = min(min_dist[color], dist)
				
				# 按距离划分势力范围
				self.territory[i, j] = list(min_dist.values()).index(min(min_dist.values()))  # 0: 黑, 1: 白, ... 其他颜色依次类推。不考虑距离相等或双活的情况，前者可忽略不计，后者按照以下算法已经实现平分。

				# 检查是否被手动覆盖
				if self.territory_override is None:
					self.territory_override = np.zeros_like(self.territory)
				territory = (self.territory + self.territory_override) % len(self.colors)  # 计算最终领地，覆盖后取模以确保在颜色范围内
		
		return territory
	
	def _board_states_similar(self, current: dict[str,List[Stone]], last: dict[str,List[Stone]], new_stone: Stone) -> bool:
		"""检查两个棋盘状态是否相似（用于打劫规则）"""
		# 检查棋子数量是否相同
		for color in self.colors:
			if len(current[color]) != len(last[color]):
				return False
		
		# 检查是否所有棋子都匹配（除了新落的棋子与上一步的某个棋子距离<1）
		def stones_match(stones1, stones2, exclude_stone):
			remaining1 = [s for s in stones1 if s is not exclude_stone] # stone is object so use is not to correctly exclude the new stone
			remaining2 = stones2.copy()
			
			for s1 in remaining1:
				matched = False
				for s2 in remaining2:
					if s1 is s2:
						remaining2.remove(s2)
						matched = True
						break
				if not matched:
					return False
			
			# 检查是否有一个石头与新石头距离<1（打劫情况）
			if len(remaining2) == 1:
				return remaining2[0].distance_to(exclude_stone) < 1.0
			return len(remaining2) == 0
		
		return stones_match(current[new_stone.color], last[new_stone.color], new_stone) and all(
			len(current[color]) == len(last[color]) and \
				all(any(s1 is s2 for s2 in last[color]) for s1 in current[color]) for color in self.colors if color != new_stone.color)
	
	def toggle_territory(self, x_idx: int, y_idx: int):
		"""手动切换领地归属"""
		key = (x_idx, y_idx)
		self.territory_override[key] += 1
		self.territory_override[key] %= len(self.colors)  # 循环切换颜色
	
	def toggle_territory_for_group(self, stone: Stone):
		"""切换整个连通块的领地归属"""
		# 获取连通块
		group = self.get_connected_group(stone, self.stones[stone.color])
		
		# 计算领地以确定哪些网格属于这个组
		grid_size = self.board_size / self.resolution
		target_value = self.colors.index(stone.color)
		
		# 找出靠近这个组的所有网格
		group_grids = set()
		for s in group:
			# 找到棋子对应的网格
			x_idx = int(s.x / grid_size)
			y_idx = int(s.y / grid_size)
			
			# 使用flood fill找出所有连续的相同颜色领地
			visited = set()
			stack = [(x_idx, y_idx)]
			
			while stack:
				xi, yi = stack.pop()
				if (xi, yi) in visited:
					continue
				if xi < 0 or xi >= self.resolution or yi < 0 or yi >= self.resolution:
					continue
				if self.territory[xi, yi] != target_value:
					continue
				
				visited.add((xi, yi))
				group_grids.add((xi, yi))
				
				# 添加相邻网格
				for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
					stack.append((xi + dx, yi + dy))
		
		# 切换这些网格的领地
		for grid in group_grids:
			self.toggle_territory(grid[0], grid[1])
	
	def find_nearest_valid_position(self, x: float, y: float, color: str, 
									max_radius: float = 5.0) -> Optional[Tuple[float, float]]:
		"""螺旋向外搜索最近的有效位置"""
		# 首先检查原位置
		if self.is_valid_move(x, y, color, check_ko=False)[0]:
			return (x, y)
		
		# 螺旋搜索
		step = 0.2
		for radius in np.arange(step, max_radius, step):
			# 在半径为radius的圆上采样点
			num_samples = int(2 * math.pi * radius / step) + 1
			for i in range(num_samples):
				angle = 2 * math.pi * i / num_samples
				test_x = x + radius * math.cos(angle)
				test_y = y + radius * math.sin(angle)
				
				if 0 <= test_x <= self.board_size and 0 <= test_y <= self.board_size:
					if self.is_valid_move(test_x, test_y, color, check_ko=False)[0]:
						return (test_x, test_y)
		
		return None
	
	def calculate_score(self) -> dict:
		"""计算双方分数（面积），已经包括棋子本身的面积"""
		territory = self.calculate_territory()
		grid_area = (self.board_size / self.resolution) ** 2
		
		areas = {color: np.sum(territory == self.colors.index(color)) * grid_area for color in self.colors}
				
		return areas

class GoBoardWidget(QWidget):
	"""围棋棋盘绘制组件"""
	def __init__(self, parent: ContinuousGoApp=None, board: ContinuousGoBoard=None, border_colors=None, fill_colors=None, territory_colors=None, connected_block_colors=None, resolution=50):
		super().__init__()
		self.parent = parent
		self.board = board
		self.border_colors = border_colors
		self.fill_colors = fill_colors
		self.territory_colors = territory_colors
		self.connected_block_colors = connected_block_colors
		self.resolution = resolution  # 用于显示和计算的分辨率
		self.selected_point = None
		self.show_territory = True
		self.editing_territory = False
		self.show_connected_blocks = True
		self.show_notations = False  # 显示记谱标志
		self.dragging_stone = None  # (x, y) 或 None
		self.drag_start_pos = None
		self.preview_stone_pos = None  # 预览棋子位置
		self.setMouseTracking(True)
		
	def sizeHint(self):
		return QSize(800, 800)
	
	def get_complementary_color(self, color: QColor) -> QColor:
		"""获取颜色的互补色"""
		r, g, b, a = color.getRgb()
		return QColor(255 - r, 255 - g, 255 - b, a)
	
	def paintEvent(self, event):
		painter = QPainter(self)
		painter.setRenderHint(QPainter.Antialiasing)
		
		# 获取组件尺寸
		width = self.width()
		height = self.height()
		margin = 20
		board_size = min(width, height) - 2 * margin
		
		# 绘制背景
		painter.fillRect(0, 0, width, height, QColor(220, 179, 92))
		
		# 绘制棋盘背景
		painter.fillRect(margin, margin, board_size, board_size, QColor(241, 196, 15))

		# 绘制星位
		star_points = np.arange(3., self.board.board_size, 6.)
		star_radius = 5
		for i in star_points:
			for j in star_points:
				screen_x = margin + (i / self.board.board_size) * board_size
				screen_y = margin + board_size - (j / self.board.board_size) * board_size
				painter.setBrush(QBrush(QColor(0, 0, 0)))
				painter.drawEllipse(QPointF(screen_x, screen_y), star_radius, star_radius)
		
		# 绘制坐标轴
		painter.setPen(QPen(QColor(0, 0, 0), 1))
		for i in range(int(self.board.board_size) + 1):
			x = margin + (i / self.board.board_size) * board_size
			painter.drawLine(x, margin, x, margin + board_size)
			painter.drawLine(margin, x, margin + board_size, x)
		
		# 绘制势力范围
		if self.show_territory:
			territory = self.board.calculate_territory()
			grid_size = board_size / self.resolution
			
			for i in range(self.resolution):
				for j in range(self.resolution):
					color = self.territory_colors[territory[i, j]]
					
					painter.fillRect(
						margin + i * grid_size,
						margin + (self.resolution - j - 1) * grid_size,
						grid_size,
						grid_size,
						color
					)
		
		# 绘制坐标转换函数
		def to_screen(x, y):
			"""将围棋坐标转换为屏幕坐标"""
			screen_x = margin + (x / self.board.board_size) * board_size
			screen_y = margin + board_size - (y / self.board.board_size) * board_size
			return screen_x, screen_y
		
		# 绘制棋子
		stone_radius = (board_size / self.board.board_size) * 0.5  # 棋子半径
		
		for stone in self.board.all_stones():
			screen_x, screen_y = to_screen(stone.x, stone.y)
			
			painter.setBrush(QBrush(self.fill_colors[self.board.colors.index(stone.color)]))
			painter.setPen(QPen(self.border_colors[self.board.colors.index(stone.color)], 2))
			
			painter.drawEllipse(
				QPointF(screen_x, screen_y),
				stone_radius,
				stone_radius
			)
			
			# 绘制记谱号（如果启用）
			if self.show_notations and stone.move_number > 0:
				painter.setPen(QPen(self.get_complementary_color(self.fill_colors[self.board.colors.index(stone.color)]), 1))
				painter.setFont(QFont("Arial", 10, QFont.Bold))
				text_rect = QRect(int(screen_x - stone_radius), int(screen_y - stone_radius), int(stone_radius * 2), int(stone_radius * 2))
				painter.drawText(text_rect, Qt.AlignCenter, str(stone.move_number))
		
		# 绘制预览棋子
		if self.preview_stone_pos:
			screen_x, screen_y = to_screen(self.preview_stone_pos[0], self.preview_stone_pos[1])
			
			fill_color_preview = copy.copy(self.fill_colors[self.board.current_player])
			fill_color_preview.setAlpha(150)  # 半透明预览颜色

			painter.setBrush(QBrush(fill_color_preview))
			painter.setPen(QPen(self.border_colors[self.board.current_player], 2, Qt.DashLine))
			
			painter.drawEllipse(
				QPointF(screen_x, screen_y),
				stone_radius,
				stone_radius
			)
			
			# 绘制预览棋子到已有同色棋子的连接虚线
			preview_stone = Stone(self.board.colors[self.board.current_player], self.preview_stone_pos[0], self.preview_stone_pos[1])
			all_same_color = self.board.stones[self.board.colors[self.board.current_player]]
			
			# 找出与预览棋子相连的棋子
			for stone in all_same_color:
				if preview_stone.distance_to(stone) < math.sqrt(2):
					stone_screen_x, stone_screen_y = to_screen(stone.x, stone.y)
					# 绘制虚线连接
					painter.setPen(QPen(QColor(127, 127, 127), 2, Qt.DashLine))
					painter.drawLine(int(screen_x), int(screen_y), int(stone_screen_x), int(stone_screen_y))
		
		# 绘制连通块（如果启用）
		if self.show_connected_blocks:
			# 为每个连通块分配不同颜色
			checked = {color:set() for color in self.board.colors}
			
			# 绘制各颜色棋子连通块的连接线
			for color in self.board.colors:
				stones = self.board.stones[color]
				color_idx = 0
				
				for stone in stones:
					if stone not in checked[color]:
						group = self.board.get_connected_group(stone, stones)
						checked[color].update(group)
						
						# 为这个连通块分配颜色
						block_color = self.connected_block_colors[color][color_idx % len(self.connected_block_colors[color])]
						
						# 绘制连接线
						for i, s1 in enumerate(group):
							screen_x1, screen_y1 = to_screen(s1.x, s1.y)
							for s2 in group[i+1:]:
								if s1.distance_to(s2) < math.sqrt(2):  # 相邻
									screen_x2, screen_y2 = to_screen(s2.x, s2.y)
									painter.setPen(QPen(block_color, 2))
									painter.drawLine(int(screen_x1), int(screen_y1), int(screen_x2), int(screen_y2))
						
						color_idx += 1
			
			# # 旧的连通块轮廓绘制方法（已注释）
			# for stone in self.board.stones["black"]:
			#	 if stone not in checked_black:
			#		 group = self.board.get_connected_group(stone, self.board.stones["black"])
			#		 checked_black.update(group)
			#		 
			#		 # 绘制连通块轮廓
			#		 color = block_colors[color_idx % len(block_colors)]
			#		 for s in group:
			#			 screen_x, screen_y = to_screen(s.x, s.y)
			#			 painter.setPen(QPen(color, 3))
			#			 painter.setBrush(Qt.NoBrush)
			#			 painter.drawEllipse(
			#				 QPointF(screen_x, screen_y),
			#				 (board_size / self.board.board_size) * 0.6,
			#				 (board_size / self.board.board_size) * 0.6
			#			 )
			#		 color_idx += 1
			# 
			# for stone in self.board.stones["white"]:
			#	 if stone not in checked_white:
			#		 group = self.board.get_connected_group(stone, self.board.stones["white"])
			#		 checked_white.update(group)
			#		 
			#		 color = block_colors[color_idx % len(block_colors)]
			#		 for s in group:
			#			 screen_x, screen_y = to_screen(s.x, s.y)
			#			 painter.setPen(QPen(color, 3))
			#			 painter.setBrush(Qt.NoBrush)
			#			 painter.drawEllipse(
			#				 QPointF(screen_x, screen_y),
			#				 (board_size / self.board.board_size) * 0.6,
			#				 (board_size / self.board.board_size) * 0.6
			#			 )
			#		 color_idx += 1
		
		# 绘制选中点
		if self.selected_point:
			screen_x, screen_y = to_screen(self.selected_point[0], self.selected_point[1])
			painter.setPen(QPen(QColor(255, 0, 0), 2))
			painter.drawEllipse(
				QPointF(screen_x, screen_y),
				stone_radius / 2,
				stone_radius / 2
			)
		
		# 绘制当前玩家
		painter.setPen(QPen(QColor(0, 0, 0)))
		painter.setFont(QFont("Arial", 12))
		current_color = f"{self.board.colors_translate[self.board.current_player]}方"
		painter.drawText(10, 20, f"当前: {current_color}")
		
		# 绘制被吃棋子和对应关系（记谱）
		if self.show_notations and len(self.board.captured_stones) > 0:
			# 在右侧空白部分显示被吃棋子
			right_margin = 20
			start_x = margin + board_size + right_margin
			start_y = margin + 20
			notation_radius = stone_radius  # 与棋盘上棋子大小相同
			
			# 遍历所有被吃棋子，找到对应的活棋
			shown_pairs = 0
			displayed_stones=[stone for stone in self.board.all_stones_queue if stone not in self.board.captured_stones]
			for captured_stone in self.board.captured_stones:
				active_stone = None
				# 找覆盖当前棋子位置（距离<1）的活棋（可能有多个）
				for s in displayed_stones:
					if s.distance_to(captured_stone) < 1.0:
						active_stone = s

						# 计算显示位置（每行2对）
						row = shown_pairs // 2
						col = shown_pairs % 2
						
						y_pos = start_y + row * (notation_radius * 2 + 10)
						x_pos = start_x + col * (notation_radius * 10 + 10)
						
						# 绘制被吃棋子
						painter.setBrush(QBrush(self.fill_colors[self.board.colors.index(captured_stone.color)]))
						painter.setPen(QPen(self.border_colors[self.board.colors.index(captured_stone.color)], 1))
						painter.drawEllipse(QPointF(x_pos, y_pos), notation_radius, notation_radius)
						
						# 绘制被吃棋子的序号（使用互补色）
						painter.setPen(QPen(self.get_complementary_color(self.fill_colors[self.board.colors.index(captured_stone.color)]), 1))
						painter.setFont(QFont("Arial", 10, QFont.Bold))
						painter.drawText(int(x_pos - notation_radius/2), int(y_pos - notation_radius/2), int(notation_radius), int(notation_radius), Qt.AlignCenter, str(captured_stone.move_number))
						
						# 绘制≈符号
						painter.setPen(QPen(QColor(0, 0, 0), 1))
						painter.setFont(QFont("Arial", 10))
						painter.drawText(int(x_pos + notation_radius + 7 - notation_radius/2), int(y_pos - notation_radius/2), int(notation_radius), int(notation_radius), Qt.AlignCenter, "≈")
						
						# 绘制活棋
						painter.setBrush(QBrush(self.fill_colors[self.board.colors.index(active_stone.color)]))
						painter.setPen(QPen(self.border_colors[self.board.colors.index(active_stone.color)], 1))
						painter.drawEllipse(QPointF(x_pos + notation_radius * 2 + 14, y_pos), notation_radius, notation_radius)
						
						# 绘制活棋的序号（使用互补色）
						painter.setPen(QPen(self.get_complementary_color(self.fill_colors[self.board.colors.index(active_stone.color)]), 1))
						painter.setFont(QFont("Arial", 10, QFont.Bold))
						painter.drawText(int(x_pos + notation_radius * 2 + 14 - notation_radius/2), int(y_pos - notation_radius/2), int(notation_radius), int(notation_radius), Qt.AlignCenter, str(active_stone.move_number))
						
						shown_pairs += 1
				
				if active_stone is None:
					displayed_stones.append(captured_stone)

					# 在棋盘上绘制较透明的被提掉的棋子
					screen_x, screen_y = to_screen(captured_stone.x, captured_stone.y)
					transparent_color = copy.copy(self.fill_colors[self.board.colors.index(captured_stone.color)])
					transparent_color.setAlpha(150)
					painter.setBrush(QBrush(transparent_color))
					painter.setPen(QPen(self.border_colors[self.board.colors.index(captured_stone.color)], 2, Qt.DashLine))
					painter.drawEllipse(QPointF(screen_x, screen_y), stone_radius, stone_radius)

					#标号
					painter.setPen(QPen(self.get_complementary_color(self.fill_colors[self.board.colors.index(captured_stone.color)]), 1))
					painter.setFont(QFont("Arial", 10, QFont.Bold))
					painter.drawText(int(screen_x - stone_radius/2), int(screen_y - stone_radius/2), int(stone_radius), int(stone_radius), Qt.AlignCenter, str(captured_stone.move_number))
	
	def mousePressEvent(self, event):
		# 获取点击位置在棋盘上的坐标
		width = self.width()
		height = self.height()
		margin = 20
		board_size = min(width, height) - 2 * margin
		
		# 转换为围棋坐标
		x = (event.pos().x() - margin) / board_size * self.board.board_size
		y = self.board.board_size - (event.pos().y() - margin) / board_size * self.board.board_size
		
		if event.button() == Qt.LeftButton and not self.editing_territory:
			# 左键：开始拖动放置棋子
			self.drag_start_pos = (x, y)
			# 寻找最近的有效位置作为预览
			valid_pos = self.board.find_nearest_valid_position(x, y, self.board.colors[self.board.current_player])
			if valid_pos:
				self.preview_stone_pos = valid_pos
				self.update()
		elif event.button() == Qt.LeftButton and self.editing_territory:
			# 左键：编辑领地（在编辑模式下）
			if 0 <= x <= self.board.board_size and 0 <= y <= self.board.board_size:
				# 检查是否点击在棋子上
				clicked_stone = None
				for stone in self.board.all_stones():
					if stone.distance_to_point((x, y)) < 1.0:
						clicked_stone = stone
						break
				
				if clicked_stone:
					# 切换整个连通块
					self.board.toggle_territory_for_group(clicked_stone)
				else:
					# 切换单个网格
					grid_size = self.board.board_size / self.resolution
					x_idx = int(x / grid_size)
					y_idx = int(y / grid_size)
					self.board.toggle_territory(x_idx, y_idx)
				self.update()
	
	def mouseMoveEvent(self, event):
		"""鼠标移动事件 - 更新预览位置"""
		if self.drag_start_pos is not None:
			width = self.width()
			height = self.height()
			margin = 20
			board_size = min(width, height) - 2 * margin
			
			x = (event.pos().x() - margin) / board_size * self.board.board_size
			y = self.board.board_size - (event.pos().y() - margin) / board_size * self.board.board_size
			
			# 寻找最近的有效位置
			valid_pos = self.board.find_nearest_valid_position(x, y, self.board.colors[self.board.current_player])
			if valid_pos:
				self.preview_stone_pos = valid_pos
				self.update()
	
	def mouseReleaseEvent(self, event):
		"""鼠标释放事件 - 确认落子"""
		if event.button() == Qt.LeftButton and self.drag_start_pos is not None:
			if self.preview_stone_pos:
				# 在预览位置落子
				if self.board.place_stone(self.preview_stone_pos[0], self.preview_stone_pos[1]):
					self.selected_point = self.preview_stone_pos

					# 重置领地覆盖
					self.board.territory_override = np.zeros_like(self.board.territory_override)
			
			# 重置拖动状态
			self.drag_start_pos = None
			self.preview_stone_pos = None
			self.update()
			self.parent.update_status()

class ContinuousGoApp(QMainWindow):
	"""主窗口"""
	def __init__(self, board_size=18.0,
		colors=["black", "white"],
		colors_translate=["黑", "白"],
		border_colors=[QColor(50, 50, 50), QColor(205, 205, 205)],
		fill_colors=[QColor(0, 0, 0), QColor(255, 255, 255)],
		territory_colors=[QColor(0, 0, 0, 50), QColor(255, 255, 255, 50)],
		connected_block_colors={"white":[
				QColor(155, 0, 0),	  # 红
				QColor(0, 155, 0),	  # 绿
				QColor(0, 0, 155),	  # 蓝
			],
			"black":[
				QColor(255, 255, 100),	  # 黄
				QColor(255, 100, 255),	  # 洋红
				QColor(100, 255, 255),	  # 青
			]},
		resolution=50
		):
		super().__init__()
		self.board = ContinuousGoBoard(self, board_size=board_size, colors=colors, colors_translate=colors_translate, resolution=resolution)
		self.init_ui(border_colors=border_colors, fill_colors=fill_colors, territory_colors=territory_colors, connected_block_colors=connected_block_colors, resolution=resolution)
		
	def init_ui(self, border_colors=None, fill_colors=None, territory_colors=None, connected_block_colors=None, resolution=50):
		self.setWindowTitle("连续围棋")
		self.setGeometry(100, 100, 900, 700)
		
		# 中央部件
		central_widget = QWidget()
		self.setCentralWidget(central_widget)
		
		# 布局
		self.main_layout = QVBoxLayout(central_widget)
		
		# 工具栏（两排）
		toolbar_container = QVBoxLayout()
		toolbar_row1 = QHBoxLayout()
		toolbar_row2 = QHBoxLayout()

		# 棋盘部件
		self.board_widget = GoBoardWidget(self, self.board, border_colors=border_colors, fill_colors=fill_colors, territory_colors=territory_colors, connected_block_colors=connected_block_colors, resolution=resolution)
		
		# 第一排按钮
		self.territory_btn = QPushButton("显示领地" if not self.board_widget.show_territory else "隐藏领地")
		self.territory_btn.clicked.connect(self.toggle_territory)
		
		self.blocks_btn = QPushButton("显示连通块" if not self.board_widget.show_connected_blocks else "隐藏连通块")
		self.blocks_btn.clicked.connect(self.toggle_connected_blocks)
		
		self.notation_btn = QPushButton("显示记谱" if not self.board_widget.show_notations else "隐藏记谱")
		self.notation_btn.clicked.connect(self.toggle_notations)
		
		self.edit_territory_btn = QPushButton(f"编辑领地模式 [{'开' if self.board_widget.editing_territory else '关'}]")
		self.edit_territory_btn.clicked.connect(self.toggle_edit_territory)
		
		# 第二排按钮
		self.count_btn = QPushButton("数子")
		self.count_btn.clicked.connect(self.count_score)
		
		self.reset_btn = QPushButton("重置")
		self.reset_btn.clicked.connect(self.reset_board)
		
		self.import_btn = QPushButton("导入")
		self.import_btn.clicked.connect(self.import_game)
		
		self.export_btn = QPushButton("导出")
		self.export_btn.clicked.connect(self.export_game)
		
		# 添加按钮到各行
		toolbar_row1.addWidget(self.territory_btn)
		toolbar_row1.addWidget(self.blocks_btn)
		toolbar_row1.addWidget(self.notation_btn)
		toolbar_row1.addWidget(self.edit_territory_btn)
		
		toolbar_row2.addWidget(self.count_btn)
		toolbar_row2.addWidget(self.reset_btn)
		toolbar_row2.addWidget(self.import_btn)
		toolbar_row2.addWidget(self.export_btn)
		
		toolbar_container.addLayout(toolbar_row1)
		toolbar_container.addLayout(toolbar_row2)
		
		# 状态标签
		self.status_label = QLabel(f"{self.board.colors_translate[self.board.current_player]}方回合")
		self.status_label.setAlignment(Qt.AlignCenter)
		self.status_label.setStyleSheet("font-size: 14px; font-weight: bold;")
		
		# 添加到布局
		self.main_layout.addLayout(toolbar_container)
		self.main_layout.addWidget(self.status_label)
		self.main_layout.addWidget(self.board_widget, 1)
		
		# 更新状态
		self.update_status()
		
	def pass_move(self):
		"""Pass"""
		self.board.current_player = (self.board.current_player + 1) % len(self.board.colors)
		self.update_status()
		
	def toggle_territory(self):
		"""切换领地显示"""
		self.board_widget.show_territory = not self.board_widget.show_territory
		self.territory_btn.setText("显示领地" if not self.board_widget.show_territory else "隐藏领地")
		self.update_status()
	
	def toggle_connected_blocks(self):
		"""切换连通块显示"""
		self.board_widget.show_connected_blocks = not self.board_widget.show_connected_blocks
		self.blocks_btn.setText("显示连通块" if not self.board_widget.show_connected_blocks else "隐藏连通块")
		self.update_status()
		
	def toggle_edit_territory(self):
		"""切换领地编辑模式"""
		self.board_widget.editing_territory = not self.board_widget.editing_territory
		mode = "开" if self.board_widget.editing_territory else "关"
		self.edit_territory_btn.setText(f"编辑领地模式 [{mode}]")
	
	def toggle_notations(self):
		"""切换记谱显示"""
		self.board_widget.show_notations = not self.board_widget.show_notations
		self.notation_btn.setText("隐藏记谱" if self.board_widget.show_notations else "显示记谱")
		self.board_widget.update()
		
	def count_score(self):
		"""数子"""
		scores = self.board.calculate_score()
		
		msg = QMessageBox(self)
		msg.setWindowTitle("数子结果")
		
		komi = {'black': 0, 'white': 7.5}  # 可以根据需要设置贴目
		scores_with_komi = {color: score + komi.get(color, 0) for color, score in scores.items()}
		msg.setText("\n".join(f"{self.board.colors_translate[self.board.colors.index(color)]}方: {score:.2f} 单位面积" for color, score in scores.items()) + \
			  f"\n贴目后:\n" + "\n".join(f"{self.board.colors_translate[self.board.colors.index(color)]}方: {score:.2f} 单位面积" for color, score in scores_with_komi.items()))
		max, max2 = heapq.nlargest(2, scores_with_komi.items(), key=lambda x: x[1])
		msg.setInformativeText(f"{self.board.colors_translate[self.board.colors.index(max[0])]}方胜，多 {max[1] - max2[1]:.2f} 子")

		msg.exec()
		
	def reset_board(self):
		"""重置棋盘"""
		reply = QMessageBox.question(self, '重置', '确定要重置棋盘吗？',
									 QMessageBox.Yes | QMessageBox.No)
		if reply == QMessageBox.Yes:
			self.board = ContinuousGoBoard(self)
			self.board_widget.board = self.board
			self.board_widget.selected_point = None
			self.edit_territory_btn.setText(f"编辑领地模式 [关]")
			self.board_widget.editing_territory = False
			self.notation_btn.setText("显示记谱")
			self.board_widget.show_notations = False
			self.update_status()
	
	def export_game(self):
		"""导出棋局"""
		filename, _ = QFileDialog.getSaveFileName(self, "导出棋局", "", "JSON文件 (*.json)")
		if not filename:
			return
		
		try:
			# 准备导出数据
			export_data = {
				"all_stones_queue": [],
				"territory_override": None,
				"board_size": self.board.board_size,
				"colors": self.board.colors,
				"colors_translate": self.board.colors_translate,
				"resolution": self.board.resolution
			}
			
			# 将棋子坐标转换为16进制
			for stone in self.board.all_stones_queue:
				stone_data = {
					"color": stone.color,
					"x": struct.pack('d', stone.x).hex(),  # 转换为16进制
					"y": struct.pack('d', stone.y).hex(),  # 转换为16进制
					"move_number": stone.move_number
				}
				export_data["all_stones_queue"].append(stone_data)
			
			# 导出territory_override
			if self.board.territory_override is not None:
				export_data["territory_override"] = self.board.territory_override.tolist()
			
			# 写入文件
			with open(filename, 'w', encoding='utf-8') as f:
				json.dump(export_data, f, ensure_ascii=False, indent=2)
			
			QMessageBox.information(self, "导出成功", f"棋局已导出到:\n{filename}")
		except Exception as e:
			QMessageBox.critical(self, "导出失败", f"导出棋局时出错:\n{str(e)}")
	
	def import_game(self):
		"""导入棋局"""
		# 由于要覆盖棋局，所以先确认用户是否要导入
		reply = QMessageBox.question(self, '导入', '导入棋局将覆盖当前棋局，确定要继续吗？',
									 QMessageBox.Yes | QMessageBox.No)
		if reply != QMessageBox.Yes:
			return
		
		filename, _ = QFileDialog.getOpenFileName(self, "导入棋局", "", "JSON文件 (*.json)")
		if not filename:
			return
		
		try:
			# 读取文件
			with open(filename, 'r', encoding='utf-8') as f:
				import_data = json.load(f)
			
			# 重置棋盘
			board_size = import_data.get("board_size", 18.0)
			colors = import_data.get("colors", ["black", "white"])
			colors_translate = import_data.get("colors_translate", ["黑", "白"])
			resolution = import_data.get("resolution", 50)
			
			self.board = ContinuousGoBoard(self, board_size=board_size, colors=colors, 
										   colors_translate=colors_translate, resolution=resolution)
			self.board_widget.board = self.board
			self.board_widget.selected_point = None
			
			# 按顺序下棋
			stones_queue = import_data.get("all_stones_queue", [])
			for stone_data in stones_queue:
				# 从16进制恢复坐标
				x = struct.unpack('d', bytes.fromhex(stone_data["x"]))[0]
				y = struct.unpack('d', bytes.fromhex(stone_data["y"]))[0]
				color = stone_data["color"]
				
				# 临时设置当前玩家以便按正确顺序下棋
				color_idx = self.board.colors.index(color)
				self.board.current_player = color_idx
				
				# 下棋（不检查Ko规则，因为是重放）
				self.board.place_stone(x, y, color)
			
			# 应用territory_override
			territory_override_data = import_data.get("territory_override")
			if territory_override_data is not None:
				self.board.territory_override = np.array(territory_override_data)
			
			# 更新UI
			self.edit_territory_btn.setText(f"编辑领地模式 [关]")
			self.board_widget.editing_territory = False
			self.notation_btn.setText("显示记谱")
			self.board_widget.show_notations = False
			self.update_status()
			
			QMessageBox.information(self, "导入成功", f"棋局已从以下文件导入:\n{filename}")
		except Exception as e:
			QMessageBox.critical(self, "导入失败", f"导入棋局时出错:\n{str(e)}")
		
	def update_status(self):
		"""更新状态显示"""
		current = f"{self.board.colors_translate[self.board.current_player]}方"
		counts = {color: len(stones) for color, stones in self.board.stones.items()}
		
		self.status_label.setText(
			f"当前回合: {current} | "+" | ".join(f"{self.board.colors_translate[self.board.colors.index(color)]}子: {count}" for color, count in counts.items())
		)
		
		# 如果棋盘有更新，刷新显示
		self.board_widget.update()

def main():
	app = QApplication(sys.argv)
	window = ContinuousGoApp()
	window.show()
	sys.exit(app.exec())

if __name__ == "__main__":
	main()