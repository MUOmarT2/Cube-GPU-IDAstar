#include<iostream>
#include<string>
#include<array>
#include<list>
#include<queue>
using namespace std;
void printit();
void make_corner();
void make_edge();
array<string, 24> corner;
array<string, 24>edge;
void move(int[12][2],int[8][2],char);
void get_scramble();
void execute(string,int );
void move_y(int);
int find_piece_edge(string );
void make_cross();
int moves_counter = 0;
int find_corner(string);
queue<string> final_ans;
void print_queue(queue<string>);
void make_corner_1l();
void make_l2();
void make_l3_cross();
void final_edge();
void oll();
void solve_last_corners();

int main()
{
	make_corner();
	make_edge();
	get_scramble();
	make_cross();
	make_corner_1l();
	make_l2();
	make_l3_cross();
	final_edge();
	oll();
	solve_last_corners();
	cout << "Follow the notations to solve the cube: " << endl;
	print_queue(final_ans);
	cout << endl << "the moves count is :";
	cout << moves_counter << endl;
}

void get_scramble()
{
	string scramble;
	cout << "Enter the scramble with the correct notations enter q to stop inputing :" << endl;
	getline(cin, scramble);
	string final_scrmble="";
	for (size_t i = 0; i < scramble.length(); i++)
	{
		if (scramble[i] == 'y' or scramble[i] == 'Y')
		{
			continue;
		}
		final_scrmble += tolower(scramble[i]);
	}
	execute(final_scrmble,1);
}

void execute(string to_do,int x=0)
{
	int swip[6][12][2] =
	{
		{{1,14},{2,13},{13,5},{14,6},{5,10},{6,9},{9,1},{10,2},{16,17},{17,18},{18,19},{19,16}},  //R,R-,L,L-U,U-,D,D-,F,F-,B,B-
		{{15,0},{12,3},{4,12},{7,15},{11,4},{8,7},{0,8},{3,11},{21,20},{22,21},{23,22},{20,23}},
		{{0,1},{1,2},{2,3},{3,0},{8,21},{9,20},{21,13},{20,12},{12,17},{13,16},{16,8},{17,9}},
		{{5,4},{6,5},{7,6},{4,7},{11,19},{23,10},{22,11},{15,23},{14,22},{18,15},{19,14},{10,18}},
		{{8,9},{9,10},{10,11},{11,8},{6,23},{7,20},{23,3},{20,2},{3,16},{2,19},{16,6},{19,7}},
		{{12,15},{15,14},{14,13},{13,12},{0,22},{21,4},{22,5},{4,18},{5,17},{18,1},{17,0},{1,21}},
	};
	int swip_edge[6][8][2]
	{
		{ {1,13},{5,9},{9,1},{13,5},{16,17},{17,18},{18,19},{19,16} },
		{ {15,3},{7,15},{11,7},{3,11},{21,20},{22,21},{23,22},{20,23} },
		{ {0,1},{1,2},{2,3},{3,0},{8,20},{20,12},{12,16},{16,8} },
		{ {5,4},{6,5},{7,6},{4,7},{10,18},{22,10},{14,22},{18,14} },
		{ {8,9},{9,10},{10,11},{11,8},{6,23},{23,2},{2,19},{19,6} },
		{ {12,15},{15,14},{14,13},{13,12},{4,17},{17,0},{0,21},{21,4} },
	};
	string lists[18] = { "r","l","u","d","f","b","r'","l'","u'","d'","f'","b'","r2","l2","u2","d2","f2","b2" };
	list<string>to_do_list;
	string part = "";
	for (size_t i = 0; i < to_do.length(); i++)
	{
		if (to_do[i] == ' ')
		{
			to_do_list.push_back(part);
			part = "";
		}
		else
		{
			part += to_do[i];
		}
	}
	to_do_list.push_back(part);
	for (list<string>::iterator ptr = to_do_list.begin(); ptr != to_do_list.end(); ptr++)
	{
		if (*ptr == "y")
		{
			execute("u d'");
			move_y(0);
		}
		else
		{ 
			for (int i = 0; i < 18; i++)
			{
				if (*ptr == lists[i] && i < 6)
				{
					move(swip[i], swip_edge[i], 'n');
					break;
				}
				else if (*ptr == lists[i] && i < 12)
				{
					move(swip[i - 6], swip_edge[i - 6], '"');
					break;
				}
				else if (*ptr == lists[i])
				{
					int casex = (i - 12);
					move(swip[casex], swip_edge[casex], 'n');
					move(swip[casex], swip_edge[casex], 'n');
					break;
				}
			}
		}
	}
	if (x != 0)
	{
		moves_counter = 0;
	}
}

void make_corner()
{
	corner.fill("-");
	corner[0] = "wrg";
	corner[1] = "wog";
	corner[2] = "wob";
	corner[3] = "wrb";
	corner[4] = "yrg";
	corner[5] = "yog";
	corner[6] = "yob";
	corner[7] = "yrb";
}

void make_edge()
{
	edge.fill("-");
	edge[0] = "wg";
	edge[1] = "wo";
	edge[2] = "wb";
	edge[3] = "wr";
	edge[4] = "yg";
	edge[5] = "yo";
	edge[6] = "yb";
	edge[7] = "yr";
	edge[9] = "bo";
	edge[17] = "og";
	edge[23] = "rb";
	edge[15] = "gr";
}

void move(int swip[12][2],int swip_edge[8][2],char side)
{
	int to_swip[4] = { 0,0,0,0 }, to_swip_cou = 0;
	string to_swip_s[4];
	int a = 1, b = 0;
	if (side == '"')
	{
		a = 0;
	    b = 1;
	}
	for (int i = 0; i < 12; i++)
	{
		if (corner[swip[i][b]]!="-" && to_swip_cou<4)
		{
			to_swip[to_swip_cou] = swip[i][a];
			to_swip_s[to_swip_cou] = corner[swip[i][b]];
			to_swip_cou++;
			corner[swip[i][b]] = "-";
		}
	}
	for (int i = 0; i < to_swip_cou; i++)
	{
		corner[to_swip[i]] = to_swip_s[i];
	}
	to_swip_cou = 0;
	for (int i = 0; i < 8; i++)
	{
		if (edge[swip_edge[i][b]]!="-" && to_swip_cou < 4)
		{
			to_swip[to_swip_cou] = swip_edge[i][a];
			to_swip_s[to_swip_cou] = edge[swip_edge[i][b]];
			to_swip_cou++;
			edge[swip_edge[i][b]] = "-";
		}
	}
	for (int i = 0; i < 4; i++)
	{
		edge[to_swip[i]] = to_swip_s[i];
	}
}

void move_y(int x=0)
{
	int to_swip[4] = { 0,0,0,0 }, to_swip_cou = 0;
	string to_swip_s[4];
	int swip[8][2] = { {9,23},{23,15},{15,17},{17,9},{11,21},{21,13},{13,19},{19,11} };
	int a = 0, b = 1;
	if (x != 0)
	{
		b = 0;
		a = 1;
	}
	for (int i = 0; i < 8; i++)
	{
		if (edge[swip[i][a]] != "-" )
		{
			to_swip[to_swip_cou] = swip[i][b];
			to_swip_s[to_swip_cou] = edge[swip[i][a]];
			to_swip_cou++;
			edge[swip[i][a]] = "-";
		}
	}
	for (int i = 0; i < 4; i++)
	{
		edge[to_swip[i]] = to_swip_s[i];
	}
}

void make_cross()
{
	string from_where[24] = { "u2 f2","u f2","f2","u' f2","b2 u2 f2","r d r' d'","","l d' l' d","f d r' d'","d r' d'","f d' l d","d' l d","u r' f r","d r d'","b d r d'","d' l' d","r' f r","r2 f r2","r f ","f"
		,"l f' l'","l2 f' l2","l' f'","f'" };
	string pieces[4] = { "yb","yo","yg","yr" };
	for (int i = 0; i < 4; i++)
	{
		int place = find_piece_edge(pieces[i]);
		execute(from_where[place]+" y");
		final_ans.push(from_where[place] +" y ") ;
	}
}

void make_corner_1l()
{
	string pieces[4] = { "yob","yog","yrg","yrb" };
	int nums[3][4] = { {0,1,2,3},{17,9,20,12},{8,21,13,16} };
	int stuck[4][3] = { {11,7,23},{22,4,15},{6,10,19},{14,5,18} };
	string starts[4] = { "u2","u","","u'" };
	string start_d[4] = { "d","d2","","d'" };
	string end_d[4] = { "d'","d2","","d" };
	string from_where[] = { "r u' r' f' u2 f","r u' r'","f' u f","r u r'" };
	for (int i = 0; i < 4; i++)
	{
		string do_it = "";
		int where = find_corner(pieces[i]);
		if (where == 6)
		{
			execute("y");
			final_ans.push("y ");
			continue;
		}
		for (int j = 0; j < 4; j++)
		{
			for (int k = 0; k < 3; k++)
			{
				if (where == stuck[j][k])
				{
					do_it = start_d[j] + " " + from_where[3] + " " + end_d[j]+" ";
					execute(do_it);
					final_ans.push(do_it);
				}
			}
		}
		where = find_corner(pieces[i]);
		for (int j = 0; j < 3; j++)
		{
			for (int k = 0; k < 4; k++)
			{
				if (where == nums[j][k])
				{
					do_it = starts[k] + " " + from_where[j] + " y ";
					execute(do_it);
					final_ans.push(do_it);
					break;
				}
			}
		}
	}
}

void make_l2()
{
	string pieces[4] = { "bo","og","gr","rb" };
	int options[2][4] = { {0,1,2,3},{20,12,16,8} };
	int stuck[2][4] = { {17,15,23,9},{13,21,11,19} };
	string start_s[4] = { "r' u r u b u' b'","l u' l' u' b' u b","l' u l u f u' f'","r u' r' u' f' u f",};
	string start[4] = { "","u'","u2","u" };
	string to_do[2] = { "f' u f r' f r f'","r u r' u' f' u' f" };
	for (int i = 0; i < 4; i++)
	{
		int where = find_piece_edge(pieces[i]);
		if (where == 9)
		{
			final_ans.push("y ");
			execute("y");
			continue;
		}
		for (int j = 0; j < 2; j++)
		{
			for (int k = 0; k < 4; k++)
			{
				if (where == stuck[j][k])
				{
					execute(start_s[k]);
					final_ans.push(start_s[k]);
				}
			}
		}
		where = find_piece_edge(pieces[i]);
		for (int j = 0; j < 2; j++)
		{
			for (int k = 0; k < 4; k++)
			{
				if (where == options[j][k])
				{
					string word = start[k] + " " + to_do[j]+" " ;
					execute(word);
					final_ans.push(word);
					break;
				}
			}
		}
		execute("y");
		final_ans.push("y ");
	}
}

int find_piece_edge(string x)
{
	for (int i = 0; i < 24; i++)
	{
		if (x == edge[i])
		{
			return i;
		}
	}
}

int find_corner(string x)
{
	for (int i = 0; i < 24; i++)
	{
		if (x == corner[i])
		{
			return i;
		}
	}
}

void printit()
{
	/*for (int i = 0; i < 24; i++)
	{
		cout << i << " " << edge[i] << endl;
	}
	cout << endl;*/
	for (int i = 0; i < 24; i++)
	{
		cout << i << " " << corner[i] << endl;
	}
	cout << endl;
}

void make_l3_cross()
{
	string edges[4] = { "r u r' u r' f r f' u2 r' f r f'","f u r u' r' u r u' r' f'","f u r u' r' f'" };
	int where[4], counter = 0;
	int top = 0;
	for (int i = 0; i < 4; i++)
	{
		if (edge[i] != "-")
		{
			top++;
			where[counter]=i;
			counter++;
		}
	}
	if (top == 0)
	{
		execute(edges[0]);
		final_ans.push(edges[0]);
	}
	else if (top == 2)
	{
		if (where[1] - where[0] == 2)
		{
			if (edge[3] == "-")
			{
				execute("u ");
				final_ans.push("u ");
			}
			execute(edges[1]);
			final_ans.push(edges[1]);
		}
		else
		{
			if (edge[3] == edge[0])
			{
				execute("u2 ");
				final_ans.push("u2 ");
			}
			else if (edge[0] == edge[1])
			{
				execute("u ");
				final_ans.push("u ");
			}
			else if (edge[2] == edge[3])
			{
				execute("u' ");
				final_ans.push("u' ");
			}
			execute(edges[2]);
			final_ans.push(edges[2]);
		}
	}
}

void final_edge()
{
	string correct[5] = { "wg","wo","wb","wr","wg" };
	string to_set[4] = { "","u' ","u2 ","u " };
	string to_do = "r u r' u r u2 r'";
	int truex = 0, where = 0;
	// truex = number of neighbouring top edges that are in the right cyclic order (g o b r):
	//   4 = the order is right, only a turn of U is missing;
	//   1 = two neighbouring edges are swapped: do the algorithm from the right side;
	//   0 = two OPPOSITE edges are swapped: the original code did nothing here and went on with a wrong cross.
	//       Doing the algorithm once from any side turns this into the "1" case, so repeat until it is 4.
	for (int attempt = 0; attempt < 3; attempt++)
	{
		truex = 0;
		for (int i = 0; i < 4; i++)
		{
			for (int j = 0; j < 4; j++)
			{
				if (edge[i] == correct[j])
				{
					if (edge[(i + 1) % 4] == correct[j + 1])
					{
						truex++;
						where = i;
						break;
					}
				}
			}
		}
		if (truex == 4)
		{
			break;
		}
		string step = (truex == 1) ? to_set[where] + to_do : to_do;
		execute(step);
		final_ans.push(step + " ");
	}
	truex = find_piece_edge("wg");
	execute(to_set[truex]);
	final_ans.push(to_set[truex]);
}


void oll()
{
	string correct[4] = { "wrg","wog","wob","wrb" };
	int correct_int[4][3] = { {0,21,12},{1,17,13},{2,9,16},{3,8,20} };
	string to_set_up[4] = { "u' ","u2 ","u ","" }, to_set[4] = { "","u' ","u2 ","u " };
	int counter = 0, place;
	string to_do = "r u' l' u r' u' l";
	while(true)
	{
		counter = 0,place=0;
		for (int i = 0; i < 4; i++)
		{
			for (int j = 0; j < 3; j++)
			{
				if (find_corner(correct[i]) == correct_int[i][j])
				{
					counter++;
					place = i;
					break;
				}
			}
		}
		if (counter == 1)
		{
			execute(to_set_up[place] + to_do);
			final_ans.push(to_set_up[place] + to_do + " ");
		}
		else if (counter == 0)
		{
			execute(to_do);
			final_ans.push(to_do + " ");
		}
		int truex = find_piece_edge("wg");
		execute(to_set[truex]);
		final_ans.push(to_set[truex] + " ");
		if (counter>1)
		{
			break;
		}
	}
}

void solve_last_corners()
{
	string do_it = "r' d' r d ";
	for(int i=0;i<4;i++)
	{
		while (corner[2] == "-" || corner[2][0]=='y')
		{
			execute(do_it);
			final_ans.push(do_it);
		}
		execute("u");
		final_ans.push("u ");
	}
}

void print_queue(queue<string>x)
{
	list<string>ans;
	string part = "";
	string to_do = "";
	while (!x.empty())
	{
		to_do += x.front();
		x.pop();
	}
	for (size_t i = 0; i < to_do.length(); i++)
	{
		if (toupper(to_do[i])!=to_do[i])
		{
			moves_counter++;
		}
		char x = toupper(to_do[i]);
		cout << x;
	}
}