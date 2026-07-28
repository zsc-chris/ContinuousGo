import sys
import numpy as np
from scipy.spatial import Voronoi
from shapely.geometry import Polygon, box
from PySide6.QtWidgets import *
from PySide6.QtCore import *
from PySide6.QtGui import *
from dataclasses import dataclass
from typing import Optional
import time
import copy
import heapq
import json
import struct

@dataclass(frozen=True)
class Stone:
	"""棋子类"""
	color: str  # 'black' 或 'white'
	x: float  # x坐标 [0, 19]
	y: float  # y坐标 [0, 19]
	move_number: int = 0  # 落子顺序号（0表示未设置）
	
	def pos(self) -> tuple[float, float]:
		return (self.x, self.y)
	
	def distance_to(self, other: Stone) -> float:
		"""计算两个棋子之间的距离"""
		return ((self.x - other.x)**2 + (self.y - other.y)**2) ** .5
	
	def distance_to_point(self, point: tuple[float, float]) -> float:
		"""计算棋子到点的距离"""
		x, y = point
		return ((self.x - x)**2 + (self.y - y)**2) ** .5

@dataclass
class Stone_territory:
	territory: Optional[Polygon] = None
	territory_override: Optional[int] = 0

class ContinuousGoBoard:
	"""连续围棋棋盘逻辑"""
	def __init__(self, parent=None, board_size=19.0, colors=["black", "white"], colors_translate=["黑", "白"]): # colors参数用于扩展颜色
		self.parent = parent
		self.board_size = board_size
		self.stones: dict[str, list[Stone]] = {color:[] for color in colors}  # 存储各颜色的棋子
		self.stones_territory: dict[Stone, Stone_territory] = {}  #存储棋子势力范围及其修正
		self.colors = colors
		self.colors_translate = colors_translate
		self.current_player = 0  # 默认第一个颜色先行
		self.last_move_time = 0
		self.history: list[dict[str, list[tuple[Stone, Stone_territory]]]] = []
		self.last_cycle_board_state: Optional[dict[str, list[Stone]]] = None  # 用于打劫规则
		self.all_stones_queue: list[Stone] = []  # 记录所有棋子（包括被吃掉的）的队列
		self.captured_stones: list[Stone] = []  # 记录被吃掉的棋子
		self.move_count = 0  # 记录当前落子数
		
	def all_stones(self) -> list[Stone]:
		"""返回所有棋子"""
		all_stones = []
		for color_stones in self.stones.values():
			all_stones.extend(color_stones)
		return all_stones
	
	def is_valid_move(self, x: float, y: float, color: str, check_superposition_only: bool = False, check_ko: bool = True, strict: bool = False) -> tuple[bool, str]:
		"""检查落子是否合法"""
		# 检查是否在棋盘内
		if x < .5 or x > self.board_size - .5 or y < .5 or y > self.board_size - .5:
			return False, "超出棋盘范围"
		
		# 检查是否与已有棋子重叠（距离小于1）
		for stone in self.all_stones():
			if stone.distance_to_point((x, y)) < 1 - 16 * np.finfo(np.float64).eps * (not strict):
				return False, "与已有棋子重叠"
		
		if check_superposition_only:
			return True, ""
		
		# 创建临时棋子检查
		test_stone = Stone(color, x, y)
		
		# 临时放置棋子以检查
		self_stones_backup = {color:self.stones[color].copy() for color in self.colors}  # 备份当前棋子状态
		self_captured_stones_backup = self.captured_stones.copy()  # 备份当前被吃棋子状态
		self.stones[color].append(test_stone)
		
		# 检查并移除被提的对方棋子
		self.check_captures(test_stone)
		
		# 检查是否自杀（放置后自己的组没有气）
		my_group = self.get_connected_group(test_stone, self.stones[color])
		if not self.has_liberty(my_group, test_stone):
			# 移除临时棋子
			self.stones = self_stones_backup  # 恢复棋子状态
			self.captured_stones = self_captured_stones_backup  # 恢复被吃棋子状态
			return False, "自杀手（无气）"
		
		# 检查打劫规则（中国规则：任何恢复到之前出现过的状态为打劫）
		if check_ko and self.last_cycle_board_state is not None:
			# 无需复制，不涉及改变历史及当前状态，直接比较当前状态和上一步状态

			# 检查是否与之前局面相同（考虑打劫）
			if self._board_states_similar(self.stones, self.last_cycle_board_state, test_stone):
				# 移除临时棋子
				self.stones = self_stones_backup  # 恢复棋子状态
				self.captured_stones = self_captured_stones_backup  # 恢复被吃棋子状态
				return False, "打劫"
		
		# 移除临时棋子
		self.stones = self_stones_backup  # 恢复棋子状态
		self.captured_stones = self_captured_stones_backup  # 恢复被吃棋子状态
		
		return True, ""
	
	def place_stone(self, x: float, y: float, color: str = None) -> bool:
		"""放置棋子"""
		if color is None:
			color = self.colors[self.current_player]
			
		valid, msg = self.is_valid_move(x, y, color, strict=False)
		if not valid:
			msg = QMessageBox(self.parent).critical(self.parent, "非法落子", msg, QMessageBox.Ok)
			# print(f"非法落子: {msg}")
			return False
		
		# 记录历史
		self.history.append({color: [(stone, copy.copy(self.stones_territory[stone])) for stone in self.stones[color]] for color in self.colors})
		
		# 更新上n-1步状态（用于打劫检查）
		try:
			self.last_cycle_board_state = {color: [stone for stone, _ in self.history[-(len(self.colors)-1)][color]] for color in self.colors}
		except: # 还没走一个循环
			pass
		
		# 放置棋子
		self.move_count += 1
		new_stone = Stone(color, x, y, move_number=self.move_count)
		self.stones[color].append(new_stone)
		self.all_stones_queue.append(new_stone)
		self.stones_territory[new_stone] = Stone_territory()

		# 统一连通块内部的领地修正
		group = self.get_connected_group(new_stone, self.stones[color])
		group_territory_override = (lambda x: max(set(x), key=lambda x_: x.count(x_)))([self.stones_territory[stone].territory_override for stone in group])

		for stone in group:
			self.stones_territory[stone].territory_override = group_territory_override
		
		# 检查提子
		self.check_captures(new_stone)
		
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
				
				if not self.has_liberty(group, last_stone):
					# 移除这个组
					for s in group:
						if s in opponent_stones:
							opponent_stones.remove(s)
							self.captured_stones.append(s)  # 记录被吃掉的棋子
	
	def get_connected_group(self, stone: Stone, stones: list[Stone]) -> list[Stone]:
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
					if dist < 2 ** .5:
						stack.append(s)
		
		return group
	
	def has_liberty(self, group: list[Stone], test_stone: Optional[Stone]=None) -> bool:
		"""检查连通块是否有气"""
		# 检查group周围的相邻点是否有空位。如果有，一定存在场上两个棋子，距离该点均为1
		places = [(stone.x + 1, stone.y) for stone in group] + [(stone.x - 1, stone.y) for stone in group] + [(stone.x, stone.y + 1) for stone in group] + [(stone.x, stone.y - 1) for stone in group] + self.evaluate_all_liberty_intersections([test_stone] if test_stone else [])

		for test_x, test_y in places:
			# print(test_x, test_y)
			connected_stones = [stone for stone in group if stone.distance_to_point((test_x, test_y)) < 2 ** .5]
			if self.is_valid_move(test_x, test_y, group[0].color, check_superposition_only=True)[0] and connected_stones:
				return (test_x, test_y), connected_stones  # 返回一个有气的点
		
		return False
	
	def calculate_territory(self):
		"""计算势力范围"""
		points = [(stone.x, stone.y) for stone in self.all_stones()]
		polygons = voronoi_in_square(points, self.board_size)
		for (stone, polygon) in zip(self.all_stones(), polygons):
			self.stones_territory[stone].territory = polygon
	
	def _board_states_similar(self, current: dict[str,list[Stone]], last: dict[str,list[Stone]], new_stone: Stone) -> bool:
		"""检查两个棋盘状态是否相似（用于打劫规则）"""
		# 检查棋子数量是否相同
		for color in self.colors:
			if len(current[color]) != len(last[color]):
				return False
		
		# 检查是否所有棋子都匹配（除了新落的棋子与上一步的某个棋子距离<1）
		def stones_match(stones1, stones2, exclude_stone):
			set1 = {s for s in stones1 if s is not exclude_stone} # stone is object so use is not to correctly exclude the new stone
			set2 = set(stones2)

			remaining_stones = set2.difference(set1)
			
			# 检查是否有一个石头与新石头距离<1（打劫情况）
			if len(remaining_stones) == 1:
				return remaining_stones.pop().distance_to(exclude_stone) < 1.0
			return len(remaining_stones) == 0
		
		return stones_match(current[new_stone.color], last[new_stone.color], new_stone) and all(set(last[color]) == set(current[color]) for color in self.colors if color != new_stone.color)
	
	def toggle_territory_for_group(self, stone: Stone):
		"""切换整个连通块的领地归属"""
		# 获取连通块
		group = self.get_connected_group(stone, self.stones[stone.color])
		
		# 切换连通块中所有子的领地归属
		for stone in group:
			self.stones_territory[stone].territory_override = (self.stones_territory[stone].territory_override + 1) % len(self.colors)  # 循环切换颜色
	
	def find_nearest_valid_position(self, x: float, y: float, color: str) -> Optional[tuple[float, float]]:
		"""由近到远搜索可能的有效位置，返回最近的有效位置"""
		places = [(x, y)] + [(x, .5), (x, self.board_size - .5), (.5, y), (self.board_size - .5, y), (.5, .5), (.5, self.board_size - .5), (self.board_size - .5, self.board_size - .5), (self.board_size - .5, .5)] + [(
			stone.x + (stone.x - x) / stone.distance_to_point((x, y)),
			stone.y + (stone.y - y) / stone.distance_to_point((x, y))
		) if stone.distance_to_point((x, y)) > 16 * np.finfo(np.float64).eps else (x + 1, y) for stone in self.all_stones()] + [(
			stone.x - (stone.x - x) / stone.distance_to_point((x, y)),
			stone.y - (stone.y - y) / stone.distance_to_point((x, y))
		) if stone.distance_to_point((x, y)) > 16 * np.finfo(np.float64).eps else (x + 1, y) for stone in self.all_stones()] + [(
			stone.x - (1 - 16 * np.finfo(np.float64).eps) * 2 ** .5 * (stone.x - x) / stone.distance_to_point((x, y)), # 可能存在必须连到已有棋子的情况
			stone.y - (1 - 16 * np.finfo(np.float64).eps) * 2 ** .5 * (stone.y - y) / stone.distance_to_point((x, y))
		) for stone in self.all_stones() if stone.distance_to_point((x, y)) > 1] + self.evaluate_all_intersections()

		# 按距离排序
		places = sorted(places, key=lambda p: ((p[0] - x) ** 2 + (p[1] - y) ** 2) ** .5)

		for test_x, test_y in places:
			if self.is_valid_move(test_x, test_y, color, check_ko=False, strict=(test_x, test_y) == (x, y))[0] and (not self.parent.board_widget.attach or any(stone.distance_to_point((test_x, test_y)) < 2 ** .5 for stone in self.stones[color])):
				return (test_x, test_y) # 这一步需要优化，尤其是提子时

		return None

	def evaluate_all_liberty_intersections(self, test_stones: list[Stone]=[]) -> list[tuple[float, float]]:
		try:
			return self.evaluate_all_liberty_intersections_result + [(
				.5, stone.y + (1 - (stone.x - .5) ** 2) ** .5
			) for stone in test_stones if stone.x <= 1.5] + [(
				.5, stone.y - (1 - (stone.x - .5) ** 2) ** .5
			) for stone in test_stones if stone.x <= 1.5] + [(
				self.board_size - .5, stone.y + (1 - (self.board_size - .5 - stone.x) ** 2) ** .5
			) for stone in test_stones if stone.x >= self.board_size - 1.5] + [(
				self.board_size - .5, stone.y - (1 - (self.board_size - .5 - stone.x) ** 2) ** .5
			) for stone in test_stones if stone.x >= self.board_size - 1.5] + [(
				stone.x + (1 - (stone.y - .5) ** 2) ** .5, .5
			) for stone in test_stones if stone.y <= 1.5] + [(
				stone.x - (1 - (stone.y - .5) ** 2) ** .5, .5
			) for stone in test_stones if stone.y <= 1.5] + [(
				stone.x + (1 - (self.board_size - .5 - stone.y) ** 2) ** .5, self.board_size - .5
			) for stone in test_stones if stone.y >= self.board_size - 1.5] + [(
				stone.x - (1 - (self.board_size - .5 - stone.y) ** 2) ** .5, self.board_size - .5
			) for stone in test_stones if stone.y >= self.board_size - 1.5] + [(
				(stone1.x + stone2.x) / 2 + (stone2.y - stone1.y) / stone1.distance_to(stone2) * (1 - stone1.distance_to(stone2) ** 2 / 4) ** .5,
				(stone1.y + stone2.y) / 2 + (stone1.x - stone2.x) / stone1.distance_to(stone2) * (1 - stone1.distance_to(stone2) ** 2 / 4) ** .5,
			) for stone1 in test_stones for stone2 in self.all_stones() if stone1 is not stone2 and stone1.distance_to(stone2) <= 2] + [(
				(stone1.x + stone2.x) / 2 - (stone2.y - stone1.y) / stone1.distance_to(stone2) * (1 - stone1.distance_to(stone2) ** 2 / 4) ** .5,
				(stone1.y + stone2.y) / 2 - (stone1.x - stone2.x) / stone1.distance_to(stone2) * (1 - stone1.distance_to(stone2) ** 2 / 4) ** .5,
			) for stone1 in test_stones for stone2 in self.all_stones() if stone1 is not stone2 and stone1.distance_to(stone2) <= 2]
		except:
			self.evaluate_all_liberty_intersections_result = [(
				.5, stone.y + (1 - (stone.x - .5) ** 2) ** .5
			) for stone in self.all_stones() if stone.x <= 1.5] + [(
				.5, stone.y - (1 - (stone.x - .5) ** 2) ** .5
			) for stone in self.all_stones() if stone.x <= 1.5] + [(
				self.board_size - .5, stone.y + (1 - (self.board_size - .5 - stone.x) ** 2) ** .5
			) for stone in self.all_stones() if stone.x >= self.board_size - 1.5] + [(
				self.board_size - .5, stone.y - (1 - (self.board_size - .5 - stone.x) ** 2) ** .5
			) for stone in self.all_stones() if stone.x >= self.board_size - 1.5] + [(
				stone.x + (1 - (stone.y - .5) ** 2) ** .5, .5
			) for stone in self.all_stones() if stone.y <= 1.5] + [(
				stone.x - (1 - (stone.y - .5) ** 2) ** .5, .5
			) for stone in self.all_stones() if stone.y <= 1.5] + [(
				stone.x + (1 - (self.board_size - .5 - stone.y) ** 2) ** .5, self.board_size - .5
			) for stone in self.all_stones() if stone.y >= self.board_size - 1.5] + [(
				stone.x - (1 - (self.board_size - .5 - stone.y) ** 2) ** .5, self.board_size - .5
			) for stone in self.all_stones() if stone.y >= self.board_size - 1.5] + [(
				(stone1.x + stone2.x) / 2 + (stone2.y - stone1.y) / stone1.distance_to(stone2) * (1 - stone1.distance_to(stone2) ** 2 / 4) ** .5,
				(stone1.y + stone2.y) / 2 + (stone1.x - stone2.x) / stone1.distance_to(stone2) * (1 - stone1.distance_to(stone2) ** 2 / 4) ** .5,
			) for stone1 in self.all_stones() for stone2 in self.all_stones() if stone1 is not stone2 and stone1.distance_to(stone2) <= 2] + [(
				(stone1.x + stone2.x) / 2 - (stone2.y - stone1.y) / stone1.distance_to(stone2) * (1 - stone1.distance_to(stone2) ** 2 / 4) ** .5,
				(stone1.y + stone2.y) / 2 - (stone1.x - stone2.x) / stone1.distance_to(stone2) * (1 - stone1.distance_to(stone2) ** 2 / 4) ** .5,
			) for stone1 in self.all_stones() for stone2 in self.all_stones() if stone1 is not stone2 and stone1.distance_to(stone2) <= 2]
			return self.evaluate_all_liberty_intersections_result

	def evaluate_all_intersections(self) -> list[tuple[float, float]]:
		try:
			return self.evaluate_all_intersections_result
		except:
			self.evaluate_all_intersections_result = [(
				.5, stone.y + (1 - 16 * np.finfo(np.float64).eps) * (2 - (stone.x - .5) ** 2) ** .5 # 可能存在必须连到已有棋子的情况
			) for stone in self.all_stones() if stone.x <= .5 + 2 ** .5] + [(
				.5, stone.y - (1 - 16 * np.finfo(np.float64).eps) * (2 - (stone.x - .5) ** 2) ** .5
			) for stone in self.all_stones() if stone.x <= .5 + 2 ** .5] + [(
				self.board_size - .5, stone.y + (1 - 16 * np.finfo(np.float64).eps) * (2 - (self.board_size - .5 - stone.x) ** 2) ** .5
			) for stone in self.all_stones() if stone.x >= self.board_size - .5 - 2 ** .5] + [(
				self.board_size - .5, stone.y - (1 - 16 * np.finfo(np.float64).eps) * (2 - (self.board_size - .5 - stone.x) ** 2) ** .5
			) for stone in self.all_stones() if stone.x >= self.board_size - .5 - 2 ** .5] + [(
				stone.x + (1 - 16 * np.finfo(np.float64).eps) * (2 - (stone.y - .5) ** 2) ** .5, .5
			) for stone in self.all_stones() if stone.y <= .5 + 2 ** .5] + [(
				stone.x - (1 - 16 * np.finfo(np.float64).eps) * (2 - (stone.y - .5) ** 2) ** .5, .5
			) for stone in self.all_stones() if stone.y <= .5 + 2 ** .5] + [(
				stone.x + (1 - 16 * np.finfo(np.float64).eps) * (2 - (self.board_size - .5 - stone.y) ** 2) ** .5, self.board_size - .5
			) for stone in self.all_stones() if stone.y >= self.board_size - .5 - 2 ** .5] + [(
				stone.x - (1 - 16 * np.finfo(np.float64).eps) * (2 - (self.board_size - .5 - stone.y) ** 2) ** .5, self.board_size - .5
			) for stone in self.all_stones() if stone.y >= self.board_size - .5 - 2 ** .5] + self.evaluate_all_liberty_intersections()
			return self.evaluate_all_intersections_result
	
	def calculate_score(self) -> dict:
		"""计算双方分数（面积），已经包括棋子本身的面积"""		
		areas = {color: sum(self.stones_territory[stone].territory.area for stone in self.stones[color]) for color in self.colors}
				
		return areas

class GoBoardWidget(QWidget):
	"""围棋棋盘绘制组件"""
	def __init__(self, parent: ContinuousGoApp=None, board: ContinuousGoBoard=None, border_colors=None, fill_colors=None, territory_colors=None, connected_block_colors=None, margin=20):
		super().__init__()
		self.parent = parent
		self.board = board
		self.border_colors = border_colors
		self.fill_colors = fill_colors
		self.territory_colors = territory_colors
		self.connected_block_colors = connected_block_colors
		self.last_stone_pos = None
		self.show_territory = True
		self.editing_territory = False
		self.attach = False
		self.show_connected_blocks = True
		self.show_liberty = False
		self.show_notations = False  # 显示记谱标志
		self.dragging_stone = None  # (x, y) 或 None
		self.preview_stone_pos = None  # 预览棋子位置
		self.margin = margin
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
		board_size = min(width, height) - 2 * self.margin
		
		# 绘制背景
		painter.fillRect(0, 0, width, height, QColor(220, 179, 92))
		
		# 绘制棋盘背景
		painter.fillRect(self.margin, self.margin, board_size, board_size, QColor(241, 196, 15))

		# 绘制星位
		star_points = np.arange(3.5, self.board.board_size, 6.)
		star_radius = 5
		for i in star_points:
			for j in star_points:
				screen_x = self.margin + (i / self.board.board_size) * board_size
				screen_y = self.margin + board_size - (j / self.board.board_size) * board_size
				painter.setBrush(QBrush(Qt.GlobalColor.black))
				painter.drawEllipse(QPointF(screen_x, screen_y), star_radius, star_radius)
		
		# 绘制坐标轴
		painter.setPen(QPen(Qt.GlobalColor.black, 1))
		for i in np.arange(.5, self.board.board_size):
			x = self.margin + (i / self.board.board_size) * board_size
			painter.drawLine(x, self.margin + 0.5 / self.board.board_size * board_size, x, self.margin + board_size - 0.5 / self.board.board_size * board_size)
			painter.drawLine(self.margin + 0.5 / self.board.board_size * board_size, x, self.margin + board_size - 0.5 / self.board.board_size * board_size, x)
		
		# 绘制坐标转换函数
		def to_screen(x, y):
			"""将围棋坐标转换为屏幕坐标"""
			screen_x = self.margin + (x / self.board.board_size) * board_size
			screen_y = self.margin + board_size - (y / self.board.board_size) * board_size
			return screen_x, screen_y
		
		# 绘制势力范围
		if self.show_territory and self.board.all_stones():	
			self.board.calculate_territory()
			for stone in self.board.all_stones():
				color = self.territory_colors[(self.board.colors.index(stone.color) + self.board.stones_territory[stone].territory_override) % len(self.board.colors)]
				painter.setPen(QPen(Qt.GlobalColor.transparent, 0))
				painter.setBrush(QBrush(color))
				painter.drawPolygon(QPolygonF(
					[QPointF(*to_screen(x, y)) for x, y in self.board.stones_territory[stone].territory.exterior.coords[:-1]]
				))
		
		# 绘制棋子
		stone_radius = (board_size / self.board.board_size) * .5  # 棋子半径
		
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
		if self.preview_stone_pos and not self.editing_territory:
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
				if preview_stone.distance_to(stone) < 2 ** .5:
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
								if s1.distance_to(s2) < 2 ** .5:  # 相邻
									screen_x2, screen_y2 = to_screen(s2.x, s2.y)
									painter.setPen(QPen(block_color, 2))
									painter.drawLine(int(screen_x1), int(screen_y1), int(screen_x2), int(screen_y2))
		
						# 绘制气（如果启用）
						if self.show_liberty:
							liberty, stones_liberty = self.board.has_liberty(group)
							screen_x_liberty, screen_y_liberty = to_screen(*liberty)
							fill_color_liberty = copy.copy(self.fill_colors[self.board.colors.index(group[0].color)])
							fill_color_liberty.setAlpha(150)  # 半透明预览颜色
				
							painter.setBrush(QBrush(fill_color_liberty))
							painter.setPen(QPen(block_color, 2, Qt.DashLine))
							painter.drawEllipse(
								QPointF(screen_x_liberty, screen_y_liberty),
								stone_radius,
								stone_radius
							)

							for stone_liberty in stones_liberty:
								screen_x, screen_y = to_screen(stone_liberty.x, stone_liberty.y)
								painter.drawLine(int(screen_x), int(screen_y), int(screen_x_liberty), int(screen_y_liberty))
						
						color_idx += 1
		
		# 绘制选中点
		if self.last_stone_pos:
			screen_x, screen_y = to_screen(self.last_stone_pos[0], self.last_stone_pos[1])
			painter.setBrush(QBrush(Qt.GlobalColor.transparent))
			painter.setPen(QPen(Qt.GlobalColor.red, 2))
			painter.drawEllipse(
				QPointF(screen_x, screen_y),
				stone_radius / 2,
				stone_radius / 2
			)
		
		# 绘制当前玩家
		painter.setPen(QPen(Qt.GlobalColor.black))
		painter.setFont(QFont("Arial", 12))
		current_color = f"{self.board.colors_translate[self.board.current_player]}方"
		painter.drawText(10, 20, f"当前: {current_color}")
		
		# 绘制被吃棋子和对应关系（记谱）
		if self.show_notations and len(self.board.captured_stones) > 0:
			# 在右侧空白部分显示被吃棋子
			right_margin = 20
			start_x = self.margin + board_size + right_margin
			start_y = self.margin + 20
			notation_radius = stone_radius  # 与棋盘上棋子大小相同
			
			# 遍历所有被吃棋子，找到对应的活棋
			shown_pairs = 0
			displayed_stones=[stone for stone in self.board.all_stones_queue if stone not in self.board.captured_stones]
			for captured_stone in self.board.captured_stones:
				active_stone = None
				# 找覆盖当前棋子位置（距离<1）的活棋（可能有多个）
				for s in displayed_stones:
					if s.distance_to(captured_stone) < 1 - 16 * np.finfo(np.float64).eps:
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
						painter.drawText(int(x_pos - notation_radius), int(y_pos - notation_radius), int(2*notation_radius), int(2*notation_radius), Qt.AlignCenter, str(captured_stone.move_number))
						
						# 绘制≈符号
						painter.setPen(QPen(Qt.GlobalColor.black, 1))
						painter.setFont(QFont("Arial", 10))
						painter.drawText(int(x_pos + notation_radius + 7 - notation_radius), int(y_pos - notation_radius), int(2*notation_radius), int(2*notation_radius), Qt.AlignCenter, "≈")
						
						# 绘制活棋
						painter.setBrush(QBrush(self.fill_colors[self.board.colors.index(active_stone.color)]))
						painter.setPen(QPen(self.border_colors[self.board.colors.index(active_stone.color)], 1))
						painter.drawEllipse(QPointF(x_pos + notation_radius * 2 + 14, y_pos), notation_radius, notation_radius)
						
						# 绘制活棋的序号（使用互补色）
						painter.setPen(QPen(self.get_complementary_color(self.fill_colors[self.board.colors.index(active_stone.color)]), 1))
						painter.setFont(QFont("Arial", 10, QFont.Bold))
						painter.drawText(int(x_pos + notation_radius * 2 + 14 - notation_radius), int(y_pos - notation_radius), int(2*notation_radius), int(2*notation_radius), Qt.AlignCenter, str(active_stone.move_number))
						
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

					# 标号
					painter.setPen(QPen(self.get_complementary_color(self.fill_colors[self.board.colors.index(captured_stone.color)]), 1))
					painter.setFont(QFont("Arial", 10, QFont.Bold))
					painter.drawText(int(screen_x - stone_radius), int(screen_y - stone_radius), int(2*stone_radius), int(2*stone_radius), Qt.AlignCenter, str(captured_stone.move_number))
	
	def mouseReleaseEvent(self, event):
		"""鼠标释放事件 - 确认落子/修改领地"""
		x, y = self.to_board(event.position())
		
		if event.button() == Qt.LeftButton and self.editing_territory:
			# 左键：编辑领地（在编辑模式下）
			if 0 <= x <= self.board.board_size and 0 <= y <= self.board.board_size:
				# 作用于距离最近的棋子
				clicked_stone = None
				min_distance = float("inf")
				for stone in self.board.all_stones():
					if stone.distance_to_point((x, y)) < min_distance:
						clicked_stone = stone
						min_distance = stone.distance_to_point((x, y))
				
				if clicked_stone:
					# 切换整个连通块
					self.board.toggle_territory_for_group(clicked_stone)

				self.update()

		elif event.button() == Qt.LeftButton and not self.editing_territory:
			# 左键：落子（不在编辑模式下）
			if self.preview_stone_pos:
				# 在预览位置落子
				self.board.place_stone(self.preview_stone_pos[0], self.preview_stone_pos[1])

				# 落子后清理
				self.cleanup()
	
	def mouseMoveEvent(self, event):
		"""鼠标移动事件 - 更新预览位置"""
		x, y = self.to_board(event.position())

		if not self.editing_territory:
			# 寻找最近的有效位置
			valid_pos = self.board.find_nearest_valid_position(x, y, self.board.colors[self.board.current_player])
			if valid_pos:
				self.preview_stone_pos = valid_pos
				self.update()

	def to_board(self, local_pos=None) -> tuple[float, float]:
		if local_pos is None:
			global_pos = QCursor.pos()
			local_pos = self.mapFromGlobal(global_pos)

		width = self.width()
		height = self.height()
		board_size = min(width, height) - 2 * self.margin

		x = (local_pos.x() - self.margin) / board_size * self.board.board_size
		y = self.board.board_size - (local_pos.y() - self.margin) / board_size * self.board.board_size

		return x, y

	def cleanup(self):
		"""确认落子后清理"""

		# 高亮上一步的棋子
		try:
			self.last_stone_pos = self.board.all_stones_queue[-1].pos()
		except:
			self.last_stone_pos = None

		# 重置交点计算结果
		try:
			del self.board.evaluate_all_intersections_result
		except:
			pass
		try:
			del self.board.evaluate_all_liberty_intersections_result
		except:
			pass
		self.board.evaluate_all_intersections()
		self.board.evaluate_all_liberty_intersections()
		
		# 寻找最近的有效位置
		x, y = self.to_board()

		valid_pos = self.board.find_nearest_valid_position(x, y, self.board.colors[self.board.current_player])
		if valid_pos:
			self.preview_stone_pos = valid_pos
		else:
			self.preview_stone_pos = None

		self.parent.update_status()

class ContinuousGoApp(QMainWindow):
	"""主窗口"""
	def __init__(self, board_size=19.0,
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
		):
		super().__init__()
		self.board = ContinuousGoBoard(self, board_size=board_size, colors=colors, colors_translate=colors_translate)
		self.init_ui(border_colors=border_colors, fill_colors=fill_colors, territory_colors=territory_colors, connected_block_colors=connected_block_colors)
		self.board_widget.cleanup()
		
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
		self.board_widget = GoBoardWidget(self, self.board, border_colors=border_colors, fill_colors=fill_colors, territory_colors=territory_colors, connected_block_colors=connected_block_colors)
		
		# 第一排按钮
		self.territory_btn = QPushButton("显示领地" if not self.board_widget.show_territory else "隐藏领地")
		self.territory_btn.clicked.connect(self.toggle_territory)
		
		self.blocks_btn = QPushButton("显示连通块" if not self.board_widget.show_connected_blocks else "隐藏连通块")
		self.blocks_btn.clicked.connect(self.toggle_connected_blocks)
		
		self.liberty_btn = QPushButton("显示气" if not self.board_widget.show_liberty else "隐藏气")
		self.liberty_btn.clicked.connect(self.toggle_liberty_display)
		
		self.notation_btn = QPushButton("显示记谱" if not self.board_widget.show_notations else "隐藏记谱")
		self.notation_btn.clicked.connect(self.toggle_notations)
		
		self.edit_territory_btn = QPushButton(f"编辑领地模式 [{'开' if self.board_widget.editing_territory else '关'}]")
		self.edit_territory_btn.clicked.connect(self.toggle_edit_territory)
		
		self.toggle_attach_btn = QPushButton(f"粘连模式 [{'开' if self.board_widget.attach else '关'}]")
		self.toggle_attach_btn.clicked.connect(self.toggle_attach)
		
		# 第二排按钮
		self.help_btn = QPushButton("帮助 (H)")
		self.help_btn.clicked.connect(self.show_rule_help)

		self.undo_move_btn = QPushButton("悔棋 (Ctrl+Z)")
		self.undo_move_btn.clicked.connect(self.undo_move)

		self.count_btn = QPushButton("数子")
		self.count_btn.clicked.connect(self.count_score)
		
		self.reset_btn = QPushButton("重置 (R)")
		self.reset_btn.clicked.connect(self.reset_board)
		
		self.import_btn = QPushButton("导入 (Ctrl+O)")
		self.import_btn.clicked.connect(self.import_game)
		
		self.export_btn = QPushButton("导出 (Ctrl+S)")
		self.export_btn.clicked.connect(self.export_game)
		
		# 添加按钮到各行
		toolbar_row1.addWidget(self.territory_btn)
		toolbar_row1.addWidget(self.blocks_btn)
		toolbar_row1.addWidget(self.liberty_btn)
		toolbar_row1.addWidget(self.notation_btn)
		toolbar_row1.addWidget(self.edit_territory_btn)
		toolbar_row1.addWidget(self.toggle_attach_btn)

		toolbar_row2.addWidget(self.help_btn)
		toolbar_row2.addWidget(self.undo_move_btn)
		toolbar_row2.addWidget(self.count_btn)
		toolbar_row2.addWidget(self.reset_btn)
		toolbar_row2.addWidget(self.import_btn)
		toolbar_row2.addWidget(self.export_btn)
		
		toolbar_container.addLayout(toolbar_row1)
		toolbar_container.addLayout(toolbar_row2)

		# 快捷键
		QShortcut(Qt.CTRL | Qt.Key_Z, self, activated=self.undo_move)
		QShortcut(Qt.CTRL | Qt.Key_S, self, activated=self.export_game)
		QShortcut(Qt.CTRL | Qt.Key_O, self, activated=self.import_game)
		QShortcut(Qt.Key_R, self, activated=self.reset_board)
		QShortcut(Qt.Key_H, self, activated=self.show_rule_help)
		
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
		
	# def pass_move(self):
	# 	"""Pass"""
	# 	self.board.current_player = (self.board.current_player + 1) % len(self.board.colors)
	# 	self.update_status()
		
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

	def toggle_liberty_display(self):
		"""切换气显示"""
		self.board_widget.show_liberty = not self.board_widget.show_liberty
		self.liberty_btn.setText("显示气" if not self.board_widget.show_liberty else "隐藏气")
		self.update_status()
		
	def toggle_edit_territory(self):
		"""切换领地编辑模式"""
		self.board_widget.editing_territory = not self.board_widget.editing_territory
		mode = "开" if self.board_widget.editing_territory else "关"
		self.edit_territory_btn.setText(f"编辑领地模式 [{mode}]")
		self.update_status()
	
	def toggle_notations(self):
		"""切换记谱显示"""
		self.board_widget.show_notations = not self.board_widget.show_notations
		self.notation_btn.setText("隐藏记谱" if self.board_widget.show_notations else "显示记谱")
		self.update_status()
	
	def toggle_attach(self):
		"""切换粘连模式"""
		self.board_widget.attach = not self.board_widget.attach
		mode = "开" if self.board_widget.attach else "关"
		self.toggle_attach_btn.setText(f"粘连模式 [{mode}]")

		# 寻找最近的有效位置
		x, y = self.board_widget.to_board()
		valid_pos = self.board.find_nearest_valid_position(x, y, self.board.colors[self.board.current_player])
		if valid_pos:
			self.board_widget.preview_stone_pos = valid_pos
		else:
			self.board_widget.preview_stone_pos = None

		self.update_status()

	def show_rule_help(self):
		help_text = (
			"连续围棋规则说明\n\n"
			"1. 棋盘大小为18间×18间，等同于正常围棋棋盘大小（19格×19格）。\n"
			"2. 不同于围棋，棋子可下在任意位置。棋子不能重叠。\n"
			"3. 距离在[1, √2)之间的两个棋子视为相邻。\n"
			"4. 棋子的气是指与之相邻的空点。\n"
			"5. 当一个棋子或一组相邻的棋子没有气时，它将被提走。\n"
			"6. 开启粘连模式可保证棋子与已有棋子相连，方便操作。\n"
			"7. 领地定义为距离一方做活/双活的棋子更近的区域的面积。\n"
			"8. 本程序无死活判定，请在错误领地上点击来切换其归属。\n"
			"9. 贴子仍为黑方贴白方3.75子，即7.5目。"
		)
		QMessageBox.information(self, "规则说明", help_text)
	
	def undo_move(self):
		"""悔棋"""
		# 消除历史
		try:
			last_step = self.board.history.pop()
		except:
			return
		
		# 更新上n-1步状态（用于打劫检查）
		try:
			self.board.last_cycle_board_state = {color: [stone for stone, _ in self.board.history[-(len(self.colors)-1)][color]] for color in self.board.colors}
		except: # 还没走一个循环
			self.board.last_cycle_board_state = None
		
		# 移除棋子
		self.board.move_count -= 1
		self.board.stones = {color: [stone for stone, _ in last_step[color]] for color in self.board.colors}
		self.board.stones_territory = {stone: stone_territory for color in self.board.colors for stone, stone_territory in last_step[color]}
		self.board.all_stones_queue.pop()
		
		# 切换玩家
		self.board.current_player = (self.board.current_player - 1) % len(self.board.colors)
		self.board.last_move_time = time.time()

		self.board_widget.cleanup()
		
	def count_score(self):
		"""数子"""
		scores = self.board.calculate_score()
		
		msg = QMessageBox(self)
		msg.setWindowTitle("数子结果")
		
		komi = {'black': -3.75, 'white': 3.75}  # 可以根据需要设置贴子
		scores_with_komi = {color: score + komi.get(color, 0) for color, score in scores.items()}
		msg.setText("\n".join(f"{self.board.colors_translate[self.board.colors.index(color)]}方: {score:.2f} 单位面积" for color, score in scores.items()) + \
			  f"\n贴子后:\n" + "\n".join(f"{self.board.colors_translate[self.board.colors.index(color)]}方: {score:.2f} 单位面积" for color, score in scores_with_komi.items()))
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
			self.board_widget.last_stone_pos = None
			self.edit_territory_btn.setText(f"编辑领地模式 [关]")
			self.board_widget.editing_territory = False
			self.notation_btn.setText("显示记谱")
			self.board_widget.show_notations = False
			self.board_widget.cleanup()
	
	def export_game(self):
		"""导出棋局"""
		filename, _ = QFileDialog.getSaveFileName(self, "导出棋局", "", "JSON文件 (*.json)")
		if not filename:
			return
		
		try:
			# 准备导出数据
			export_data = {
				"all_stones_queue": [],
				"board_size": self.board.board_size,
				"colors": self.board.colors,
				"colors_translate": self.board.colors_translate,
				"territory_override_history": [{stone.move_number: stone_territory.territory_override for color in step for stone, stone_territory in step[color]} for step in self.board.history[1:]] + [{stone.move_number: stone_territory.territory_override for stone, stone_territory in self.board.stones_territory.items()}],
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
			board_size = import_data.get("board_size", 19.0)
			colors = import_data.get("colors", ["black", "white"])
			colors_translate = import_data.get("colors_translate", ["黑", "白"])
			
			self.board = ContinuousGoBoard(self, board_size=board_size, colors=colors, 
										   colors_translate=colors_translate)
			self.board_widget.board = self.board
			self.board_widget.last_stone_pos = None
			
			# 按顺序下棋
			stones_queue = import_data.get("all_stones_queue", [])
			territory_override_history = import_data.get("territory_override_history", [])
			for stone_data, stone_territory_override in zip(stones_queue, territory_override_history):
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
				for move_number, territory_override in stone_territory_override.items():
					for stone in self.board.all_stones():
						if stone.move_number == int(move_number):
							break
					self.board.stones_territory[stone].territory_override = territory_override
			
			# 更新UI
			self.edit_territory_btn.setText(f"编辑领地模式 [关]")
			self.board_widget.editing_territory = False
			self.notation_btn.setText("显示记谱")
			self.board_widget.show_notations = False
			self.board_widget.cleanup()
			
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

def voronoi_in_square(points, board_size, buffer_distance=None):
    """
    计算给定点集在正方形 [0, board_size] x [0, board_size] 内的 Voronoi 分割。

    参数：
        points : list of (x, y) 或 numpy array (N, 2)
            内部点坐标。
        board_size : float
            正方形的边长。
        buffer_distance : float, optional
            外部正方形外扩的距离。若为 None，则默认为 board_size（即外部正方形边长为 3*board_size）。
            注意：该值必须 >= board_size 才能保证外部顶点不干扰内部区域的边界。

    返回：
        polygons : list of shapely.geometry.Polygon
            每个内部点对应的裁剪后的 Voronoi 多边形。
    """
    points = np.asarray(points)
    if buffer_distance is None:
        buffer_distance = board_size

    # 1. 构造外部正方形的四个顶点（严格位于原始正方形外部，且不包含原顶点）
    # 外部正方形范围：[-buffer_distance, board_size + buffer_distance] 的平方
    # 其顶点为：
    outer_corners = [
        (-buffer_distance, -buffer_distance),
        (-buffer_distance, board_size + buffer_distance),
        (board_size + buffer_distance, -buffer_distance),
        (board_size + buffer_distance, board_size + buffer_distance)
    ]
    all_points = np.vstack([points, outer_corners])  # 内部点在前，外部点在后

    # 2. 计算 Voronoi 图
    vor = Voronoi(all_points)

    # 3. 定义原始正方形边界（用于裁剪）
    square = box(0, 0, board_size, board_size)

    # 4. 提取每个内部点的 Voronoi 区域
    polygons = []
    n_inner = len(points)  # 内部点数量，索引为 0 ~ n_inner-1

    for i in range(n_inner):
        region_idx = vor.point_region[i]       # 该点对应的区域索引
        region = vor.regions[region_idx]       # 顶点索引列表

        # 获取顶点坐标
        verts = [vor.vertices[v] for v in region]
        poly = Polygon(verts)

        # 与正方形取交集
        inter = poly.intersection(square)
        polygons.append(inter)

    return polygons

def main():
	app = QApplication(sys.argv)
	window = ContinuousGoApp()
	window.show()
	sys.exit(app.exec())

if __name__ == "__main__":
	main()